"""tests/test_score_news.py -- checks for the scoring harness that need no model or GPU.
Run from the repo root:  pytest tests/test_score_news.py -q
"""
import pandas as pd
import pytest

import score_news as sn

GOOD = '{"relevant": true, "event_type": "earnings", "sentiment": 0.4, "confidence": 0.9}'


# ---- reading replies ---------------------------------------------------------------------

def test_plain_json_reply():
    labels, ok = sn._extract_labels(GOOD)
    assert ok and labels["event_type"] == "earnings" and labels["sentiment"] == 0.4


def test_answer_after_reasoning_wins():
    """Thinking models reason first; braces or a draft in the reasoning must not be taken."""
    draft = '{"relevant": false, "event_type": "other", "sentiment": -0.9, "confidence": 0.1}'
    text = f"Let me think {{about this}}. A draft: {draft}. Final answer:</think>\n{GOOD}"
    labels, ok = sn._extract_labels(text)
    assert ok and labels["relevant"] == 1 and labels["sentiment"] == 0.4


def test_gpt_oss_style_reply():
    text = f"analysisThe headline is about results.assistantfinal{GOOD}"
    assert sn._extract_labels(text)[1]


@pytest.mark.parametrize("text", [
    "", "no json here", '{"relevant": true}', '{"relevant": true, "event_type": "weather", '
    '"sentiment": 0.1, "confidence": 0.5}', '{"relevant": true, "event_type": "earnings",',
])
def test_bad_replies_fail(text):
    labels, ok = sn._extract_labels(text)
    assert not ok and labels == sn._empty_labels()


# ---- the scoring loop (fake backends) ----------------------------------------------------

class Scripted:
    """Backend that returns canned replies in order: (text, cut_off)."""
    gpu_type = device = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def many(self, texts):
        self.calls.append(len(texts))
        return [(t, 10, 5, 0.01, cut) for t, cut in (self.replies.pop(0) for _ in texts)]


ROWS = pd.DataFrame({"news_id": [1, 2], "ticker": ["AAA", "BBB"], "company": ["A", "B"],
                     "title": ["t1", "t2"], "summary": ["s1", "s2"]})


def test_invalid_reply_retried_once():
    be = Scripted([(GOOD, False), ("oops", False), (GOOD, False)])
    out = sn._score_chunk(be, ROWS, "m", cutoff_fails=False)
    assert be.calls == [2, 1]
    assert [r["valid_json"] for r in out] == [1, 1]
    assert out[1]["in_tokens"] == 20  # both attempts counted


def test_cut_off_reply_fails_without_retry():
    """Spec: an Olmo reply cut off at the cap counts as a failure, even if JSON was parsed."""
    be = Scripted([(GOOD, False), (GOOD, True)])
    out = sn._score_chunk(be, ROWS, "olmo3_7b_think", cutoff_fails=True)
    assert be.calls == [2]
    assert [r["valid_json"] for r in out] == [1, 0]
    assert out[1]["sentiment"] == 0.0 and out[1]["event_type"] == ""


def test_model_settings_match_spec():
    assert sn.MODEL_SETTINGS["olmo3_7b_think"]["max_new_tokens"] == 2048
    assert sn.MODEL_SETTINGS["olmo3_7b_think"]["cutoff_fails"]
    assert sn.MODEL_SETTINGS["gpt_oss_20b"]["reasoning_effort"] == "low"


# ---- eval set and cost log (dry run end to end) ------------------------------------------

def test_dry_run_eval_set(tmp_path, monkeypatch):
    news = pd.DataFrame({
        "news_id": [1, 2, 3, 4], "ticker": ["AAA", "AAA", "BBB", "BBB"],
        "company": ["A", "A", "B", "B"], "title": list("wxyz"), "summary": list("wxyz"),
        "decision_date": ["2023-01-03", "2023-01-03", "2025-02-03", "2025-02-04"],
        "keep": [1, 1, 1, 0]})
    labels = pd.DataFrame({"news_id": [1, 2, 3, 4], "ticker": ["AAA", "AAA", "BBB", "BBB"],
                           "split": ["check", "train", "post", "post"]})
    news.to_csv(tmp_path / "news.csv", index=False)
    labels.to_csv(tmp_path / "labels.csv", index=False)
    monkeypatch.setattr(sn, "LABELS_PATH", tmp_path / "labels.csv")
    monkeypatch.setattr(sn, "COST_PATH", tmp_path / "cost.csv")
    out = tmp_path / "scores.csv"

    sn.score("qwen_tiny", None, out, None, None, True, None, eval_set=True,
             gpu_hourly_usd=1.0, in_path=tmp_path / "news.csv")

    scores = pd.read_csv(out)
    assert list(scores.columns) == sn.SCORE_COLS
    assert sorted(zip(scores["news_id"], scores["ticker"])) == [(1, "AAA"), (3, "BBB")]
    cost = pd.read_csv(tmp_path / "cost.csv").iloc[0]
    assert cost["n_rows"] == 2 and cost["n_stock_days"] == 2 and cost["gpu_hourly_usd"] == 1.0

    sn.score("qwen_tiny", None, out, None, None, True, None, eval_set=True,
             in_path=tmp_path / "news.csv")          # resume: nothing new
    assert len(pd.read_csv(out)) == 2


def test_stock_days_counts_ticker_date_pairs():
    df = pd.DataFrame({"ticker": ["A", "A", "A", "B"],
                       "decision_date": ["d1", "d1", "d2", "d1"]})
    assert sn._stock_days(df) == 3
