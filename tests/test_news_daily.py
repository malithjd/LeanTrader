"""tests/test_news_daily.py -- checks for news_daily.py and news_daily.csv.
Run from the repo root:  pytest tests/test_news_daily.py -q

The rule tests use small made-up data and always run. The file checks are skipped until
data/interim/news_daily.csv exists (build it with `python news_daily.py`).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dating import is_trading_day, trading_days
from news_daily import (AVAIL_MIN_ARTICLES, AVAIL_WINDOW, COLUMNS, COUNT_COLS, SENT_COLS,
                        build_news_daily, news_available)

ROOT = Path(__file__).resolve().parent.parent
DAILY = ROOT / "data/interim/news_daily.csv"

DAYS = trading_days("2018-01-01", "2018-12-31")
TICKERS = ["AAA", "BBB"]


def _news(rows):
    """rows: (ticker, day index into DAYS, keep) -> a news_clean-shaped frame."""
    return pd.DataFrame(
        [(i, t, DAYS[d].strftime("%Y-%m-%d"), k) for i, (t, d, k) in enumerate(rows)],
        columns=["news_id", "ticker", "decision_date", "keep"])


def _flag(news, ticker, day):
    f = news_available(news, DAYS, TICKERS)
    return int(f.loc[(f["ticker"] == ticker) & (f["date"] == DAYS[day]), "is_news_available"].iloc[0])


def _random_news(seed, n=50):
    """Sparse on purpose (about 5 kept articles per ticker per 60 days), so the flag flips."""
    rng = np.random.default_rng(seed)
    return _news([(rng.choice(TICKERS), int(rng.integers(len(DAYS))), int(rng.random() < 0.8))
                  for _ in range(n)])


# ---- the leakage test MJ asked for -------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_flag_ignores_day_t_and_later(seed):
    """Adding or removing articles on day t or later must not change the flag on day t."""
    news = _random_news(seed)
    base = news_available(news, DAYS, TICKERS).set_index(["date", "ticker"])["is_news_available"]
    assert 0.2 < base.iloc[2 * AVAIL_WINDOW:].mean() < 0.8, "test data must sit near the threshold"
    rng = np.random.default_rng(100 + seed)
    for t in [AVAIL_WINDOW, AVAIL_WINDOW + 1, 100, 180, len(DAYS) - 1]:
        day_idx = news["decision_date"].map(lambda d: DAYS.get_loc(pd.Timestamp(d)))
        removed = news[day_idx < t]
        added = pd.concat([news, _news([(rng.choice(TICKERS), int(d), 1)
                                        for d in [t, *rng.integers(t, len(DAYS), 30)]])],
                          ignore_index=True)
        added["news_id"] = range(len(added))
        upto = base.index.get_level_values("date") <= DAYS[t]
        for changed in (removed, added):
            f = news_available(changed, DAYS, TICKERS).set_index(["date", "ticker"])["is_news_available"]
            pd.testing.assert_series_equal(f[upto], base[upto])


# ---- the rule itself ---------------------------------------------------------------------

def test_threshold_and_window_edges():
    t = 100
    five_at_edge = _news([("AAA", t - AVAIL_WINDOW, 1)] * AVAIL_MIN_ARTICLES)
    assert _flag(five_at_edge, "AAA", t) == 1          # t-60 is inside the window
    assert _flag(five_at_edge, "AAA", t + 1) == 0      # ... and t-61 is not
    four = _news([("AAA", t - 1, 1)] * (AVAIL_MIN_ARTICLES - 1))
    assert _flag(four, "AAA", t) == 0
    five_on_t = _news([("AAA", t, 1)] * AVAIL_MIN_ARTICLES)
    assert _flag(five_on_t, "AAA", t) == 0              # day t itself never counts
    assert _flag(five_on_t, "AAA", t + 1) == 1


def test_only_kept_articles_count():
    t = 100
    assert _flag(_news([("AAA", t - 1, 0)] * 10), "AAA", t) == 0


def test_first_60_days_are_zero():
    busy = _news([("AAA", d, 1) for d in range(len(DAYS)) for _ in range(3)])
    f = news_available(busy, DAYS, TICKERS)
    aaa = f[f["ticker"] == "AAA"].set_index("date")["is_news_available"]
    assert (aaa.iloc[:AVAIL_WINDOW] == 0).all()
    assert (aaa.iloc[AVAIL_WINDOW:] == 1).all()


def _scores(news, rows):
    """rows: (news_id, sentiment, confidence, event_type, relevant)."""
    s = pd.DataFrame(rows, columns=["news_id", "sentiment", "confidence", "event_type", "relevant"])
    s = s.merge(news[["news_id", "ticker"]], on="news_id")
    return s.assign(model="m", valid_json=1)


def test_features_and_blanking():
    t = 100
    covered = [("AAA", t - 10, 1)] * 5                   # makes AAA available on day t
    today = [("AAA", t, 1)] * 3 + [("BBB", t, 1)]        # BBB has news but no coverage
    news = _news(covered + today)
    ids = news["news_id"].tolist()
    scores = _scores(news, [
        *[(i, 0.0, 1.0, "other", 1) for i in ids[:5]],
        (ids[5], 0.6, 0.5, "earnings", 1),
        (ids[6], -0.9, 1.0, "legal_regulatory", 1),
        (ids[7], 0.9, 1.0, "other", 0),                   # not relevant: ignored
        (ids[8], 0.5, 1.0, "earnings", 1),
    ])
    out = build_news_daily(news, scores, TICKERS, start="2018-01-01", end="2018-12-31")
    assert list(out.columns) == COLUMNS
    day = DAYS[t].strftime("%Y-%m-%d")
    a = out[(out["date"] == day) & (out["ticker"] == "AAA")].iloc[0]
    assert (a["has_news"], a["is_news_available"], a["n_news"]) == (1, 1, 2)
    assert a["sent_mean"] == pytest.approx(-0.15)
    assert a["sent_conf_wtd"] == pytest.approx((0.6 * 0.5 - 0.9) / 1.5)
    assert a["sent_extreme"] == pytest.approx(-0.9)
    assert (a["n_pos"], a["n_neg"], a["evt_earnings"], a["evt_legal"]) == (1, 1, 1, 1)
    assert a["sent_mean_5d"] == pytest.approx((0.6 - 0.9) / 2)   # older articles are > 5 days back
    b = out[(out["date"] == day) & (out["ticker"] == "BBB")].iloc[0]
    assert (b["has_news"], b["is_news_available"], b["n_news"], b["evt_earnings"]) == (1, 0, 1, 1)
    assert b[SENT_COLS].isna().all()                     # coverage gap: empty, not 0


# ---- the built file ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def daily():
    if not DAILY.exists():
        pytest.skip(f"{DAILY.relative_to(ROOT)} not present yet")
    return pd.read_csv(DAILY, dtype={"ticker": str, "date": str})


def test_file_columns_and_types(daily):
    assert list(daily.columns) == COLUMNS
    for col in COUNT_COLS:
        assert pd.api.types.is_integer_dtype(daily[col]), col
    for col in SENT_COLS:
        assert pd.api.types.is_float_dtype(daily[col]), col


def test_file_keys(daily):
    assert not daily.duplicated(["date", "ticker", "model"]).any()
    assert daily["date"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()
    for d in daily["date"].drop_duplicates().sample(50, random_state=0):
        assert is_trading_day(d), d


def test_file_values(daily):
    assert set(daily["has_news"].unique()) <= {0, 1}
    assert set(daily["is_news_available"].unique()) <= {0, 1}
    assert ((daily["n_news"] > 0) == (daily["has_news"] == 1)).all()
    assert daily["n_news"].between(0, 5).all()
    assert (daily[["n_pos", "n_neg"]].sum(axis=1) <= daily["n_news"]).all()
    for col in SENT_COLS:
        assert daily[col].dropna().between(-1, 1).all(), col
    no_news = daily["has_news"] == 0
    assert daily.loc[no_news, ["sent_mean", "sent_conf_wtd", "sent_extreme"]].isna().all().all()
    assert daily.loc[daily["is_news_available"] == 0, SENT_COLS].isna().all().all()


def test_file_flag_same_for_every_model(daily):
    per = daily.groupby(["date", "ticker"])["is_news_available"].nunique()
    assert (per == 1).all()
