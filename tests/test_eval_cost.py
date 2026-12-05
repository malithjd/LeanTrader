"""tests/test_eval_cost.py -- checks for eval_cost.py and eval_cost.csv.
Run from the repo root:  pytest tests/test_eval_cost.py -q

The rule tests use a small made-up cost log and always run. The file check is skipped until
data/interim/eval_cost.csv exists (build it with `python eval_cost.py`).
"""
from pathlib import Path

import pandas as pd
import pytest

from eval_cost import COLUMNS, build_eval_cost

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/interim/eval_cost.csv"

LOG_COLS = ["run_id", "run_date", "owner", "model", "stage", "n_rows", "n_stock_days",
            "wall_seconds", "gpu_type", "gpu_hourly_usd", "api_cost_usd", "in_tokens",
            "out_tokens"]


def _log(rows):
    return pd.DataFrame(rows, columns=LOG_COLS)


ROWS = [
    # API runs: 2 TradingAgents stock-days at $0.40 and $0.60 -> $0.50 per decision
    ("ta1", "2026-12-05", "nati", "ta", "tradingagents", 1, 1, 200, None, 0.0, 0.40, 1, 1),
    ("ta2", "2026-12-05", "nati", "ta", "tradingagents", 1, 1, 200, None, 0.0, 0.60, 1, 1),
    ("lab", "2026-11-26", "nati", "gemini", "label", 600, 500, 100, None, 0.0, 4.00, 1, 1),
    # GPU runs: 3,600 s at $1/h = $1
    ("ft", "2026-12-01", "b", "llama32_3b_ft", "finetune", 400, None, 3600, "L4", 1.0, 0.0, None, None),
    ("sc", "2026-12-01", "b", "llama32_3b_ft", "score", 2000, 1000, 3600, "L4", 1.0, 0.0, 1, 1),
    # same model and stage, different owners: two rows
    ("g1", "2026-12-04", "nati", "gpt_oss_20b", "score", 200, 100, 360, "A100", 1.0, 0.0, 1, 1),
    ("g2", "2026-12-01", "b", "gpt_oss_20b", "score", 400, 200, 360, "A100", 1.0, 0.0, 1, 1),
    # no price at all: left out
    ("smoke", "2026-11-28", "root", "olmo", "score", 5, 5, 170, "cuda", 0.0, 0.0, 1, 1),
    # run on a local machine: kept, at $0
    ("fb", "2026-12-03", "b", "finbert", "score", 2000, 1000, 1692, "local", 0.0, 0.0, 1, 0),
]


@pytest.fixture
def table():
    return build_eval_cost(_log(ROWS))


def _row(t, model, stage, owner=None):
    m = (t["model"] == model) & (t["stage"] == stage)
    if owner:
        m &= t["owner"] == owner
    assert m.sum() == 1
    return t[m].iloc[0]


def test_columns(table):
    assert list(table.columns) == COLUMNS


def test_unpriced_run_left_out(table):
    assert "olmo" not in set(table["model"])


def test_runs_of_one_model_added_up(table):
    ta = _row(table, "ta", "tradingagents")
    assert ta["n_runs"] == 2 and ta["n_stock_days"] == 2
    assert ta["total_cost_usd"] == pytest.approx(1.0)
    assert ta["cost_per_decision_usd"] == pytest.approx(0.5)
    assert ta["x_cheaper_than_tradingagents"] == 1


def test_gpu_cost_and_ratio(table):
    sc = _row(table, "llama32_3b_ft", "score")
    assert sc["total_cost_usd"] == pytest.approx(1.0)            # 3,600 s at $1/h
    assert sc["cost_per_decision_usd"] == pytest.approx(0.001)   # $1 / 1,000 stock-days
    assert sc["x_cheaper_than_tradingagents"] == 500             # 0.5 / 0.001


def test_owners_kept_apart(table):
    assert _row(table, "gpt_oss_20b", "score", "nati")["n_stock_days"] == 100
    assert _row(table, "gpt_oss_20b", "score", "b")["n_stock_days"] == 200


def test_all_in_adds_labels_finetune_and_scoring(table):
    a = _row(table, "llama32_3b_ft", "all_in")
    assert a["total_cost_usd"] == pytest.approx(4.0 + 1.0 + 1.0)
    assert a["n_stock_days"] == 1000
    assert a["cost_per_decision_usd"] == pytest.approx(0.006)


def test_local_run_kept_at_zero(table):
    fb = _row(table, "finbert", "score")
    assert fb["total_cost_usd"] == 0 and fb["cost_per_decision_usd"] == 0
    assert pd.isna(fb["x_cheaper_than_tradingagents"])
    assert fb["cost_basis"] == "local machine, no spend"


def test_finetune_has_no_per_decision_cost(table):
    ft = _row(table, "llama32_3b_ft", "finetune")
    assert pd.isna(ft["cost_per_decision_usd"]) and pd.isna(ft["x_cheaper_than_tradingagents"])


@pytest.mark.skipif(not OUT.exists(), reason="build data/interim/eval_cost.csv first")
def test_file():
    t = pd.read_csv(OUT)
    assert list(t.columns) == COLUMNS
    assert (t["stage"] == "tradingagents").sum() == 1
    assert (t["total_cost_usd"] >= 0).all()
