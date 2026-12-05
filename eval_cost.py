"""Cost per decision for every news reader, compared with TradingAgents.

Owner: Nati. Spec: "Evals -> cost and speed". A decision is one stock on one day.

Reads:
    data/interim/cost_log.csv    one row per run (teacher labels, fine-tune, scoring runs,
                                 TradingAgents runs)
Writes:
    data/interim/eval_cost.csv   one row per (model, stage, owner)

How a run is priced (spec):
    rented GPU run: gpu_hourly_usd x wall_seconds / 3600
    API run:        api_cost_usd
    run on your own machine (gpu_type = "local"): $0, nothing was spent
Any other run with neither a GPU price nor an API bill can't be priced (e.g. a test run
logged without one). It is left out, with a note on screen.

Runs of the same model, stage and owner are added up: total cost / total stock-days. So the
five TradingAgents stock-days give one row, and the two gpt-oss runs (Nati's 2,000-article
benchmark and Bereket's 2025-26 run for the ranker) stay separate rows.

Two derived rows:
    the student "all in": teacher labels + fine-tune + scoring every article, over the
        stock-days the student scored. Labels and training are one-off costs; spreading
        them over the scored stock-days is the spec's "cheaper per decision" claim at its
        most conservative.
    x_cheaper_than_tradingagents: TradingAgents' cost per decision / this row's.

Usage:
    python eval_cost.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
INTERIM = ROOT / "data" / "interim"
COST_LOG = INTERIM / "cost_log.csv"
OUT = INTERIM / "eval_cost.csv"

STUDENT = "llama32_3b_ft"
TEACHER_STAGE = "label"
TA_STAGE = "tradingagents"
LOCAL = "local"  # gpu_type of a run on your own machine: costs nothing

COLUMNS = ["model", "stage", "owner", "n_runs", "n_rows", "n_stock_days", "total_cost_usd",
           "cost_per_decision_usd", "x_cheaper_than_tradingagents", "cost_basis", "run_ids"]


def run_cost(log: pd.DataFrame) -> pd.Series:
    """USD per run: API bill plus GPU hours x hourly price."""
    gpu = log["wall_seconds"].fillna(0) / 3600 * log["gpu_hourly_usd"].fillna(0)
    return log["api_cost_usd"].fillna(0) + gpu


def _basis(g: pd.DataFrame) -> str:
    if g["gpu_type"].astype(str).str.lower().eq(LOCAL).all():
        return "local machine, no spend"
    if (g["api_cost_usd"].fillna(0) > 0).any():
        return "API bill"
    gpus = sorted({f"{t} at ${p:g}/h" for t, p in zip(g["gpu_type"], g["gpu_hourly_usd"])})
    return "GPU time: " + "; ".join(gpus)


def build_eval_cost(log: pd.DataFrame) -> pd.DataFrame:
    log = log.copy()
    log["cost"] = run_cost(log)
    local = log["gpu_type"].astype(str).str.lower().eq(LOCAL)
    unpriced = (log["cost"] <= 0) & ~local
    for r in log[unpriced].itertuples():
        print(f"left out (no price): {r.run_id} {r.model} {r.stage}")
    log = log[~unpriced]

    rows = []
    for (model, stage, owner), g in log.groupby(["model", "stage", "owner"], sort=False):
        days = g["n_stock_days"].sum(min_count=1)
        rows.append({
            "model": model, "stage": stage, "owner": owner, "n_runs": len(g),
            "n_rows": g["n_rows"].sum(), "n_stock_days": days,
            "total_cost_usd": g["cost"].sum(),
            "cost_basis": _basis(g),
            "run_ids": ";".join(g["run_id"].astype(str)),
        })
    out = pd.DataFrame(rows)

    # The student, all in: teacher labels + fine-tune + scoring, over the scored stock-days.
    parts = {
        "label": out[out["stage"] == TEACHER_STAGE],
        "finetune": out[(out["model"] == STUDENT) & (out["stage"] == "finetune")],
        "score": out[(out["model"] == STUDENT) & (out["stage"] == "score")],
    }
    if all(len(p) == 1 for p in parts.values()):
        score = parts["score"].iloc[0]
        out = pd.concat([out, pd.DataFrame([{
            "model": STUDENT, "stage": "all_in", "owner": "team", "n_runs": 3,
            "n_rows": score["n_rows"], "n_stock_days": score["n_stock_days"],
            "total_cost_usd": sum(p["total_cost_usd"].iloc[0] for p in parts.values()),
            "cost_basis": "teacher labels + fine-tune + scoring, over the scored stock-days",
            "run_ids": ";".join(p["run_ids"].iloc[0] for p in parts.values()),
        }])], ignore_index=True)
    else:
        print("all_in row skipped: needs exactly one label, one finetune and one "
              f"{STUDENT} score row")

    out["cost_per_decision_usd"] = out["total_cost_usd"] / out["n_stock_days"]
    ta = out[out["stage"] == TA_STAGE]
    if len(ta) == 1:
        per = out["cost_per_decision_usd"]
        out["x_cheaper_than_tradingagents"] = (  # empty for $0 runs, not infinity
            ta["cost_per_decision_usd"].iloc[0] / per.where(per > 0))
    else:
        print(f"x_cheaper_than_tradingagents left empty: {len(ta)} TradingAgents rows")
        out["x_cheaper_than_tradingagents"] = float("nan")

    out["total_cost_usd"] = out["total_cost_usd"].round(4)
    out["cost_per_decision_usd"] = out["cost_per_decision_usd"].map(
        lambda v: float(f"{v:.3g}") if pd.notna(v) else v)
    out["x_cheaper_than_tradingagents"] = out["x_cheaper_than_tradingagents"].round(0)
    out["n_stock_days"] = out["n_stock_days"].astype("Int64")
    return out[COLUMNS].sort_values("cost_per_decision_usd", ascending=False,
                                    na_position="last").reset_index(drop=True)


def main() -> None:
    out = build_eval_cost(pd.read_csv(COST_LOG))
    out.to_csv(OUT, index=False)
    with pd.option_context("display.width", 200, "display.max_colwidth", 40):
        print(out.drop(columns=["run_ids"]).to_string(index=False))
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
