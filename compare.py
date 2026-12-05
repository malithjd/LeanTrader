"""Does news help? Change in Rank IC of each news variant vs the baseline, same ranker.
Also: LSTM vs GRU on the baseline features (does the recurrent cell matter?).

Owner: MJ. Spec: "Evals -> Ranking": change vs factors-only with a 95% block-bootstrap
interval (20-day blocks).

Test-time swaps (variant swap+<reader>, test run only; see walkforward.TEST_SWAP and
docs/decisions.md) are compared with the baseline and with the ranker they were swapped
into, so the second row is "what the bigger reader adds" on the same trained ranker.

Reads data/results/preds_{stage}_{model}_{variant}.csv and writes
data/results/compare_{stage}.csv: one row per (model, variant) vs (model, base).

Usage:
    python compare.py            # validation
    python compare.py --test     # test run
"""

from __future__ import annotations

import argparse

import pandas as pd

from metrics import bootstrap_ci, daily_ic, ic_diff_ci
from walkforward import INTERIM, RESULTS, TEST_SWAP


def _ic(stage: str, model: str, variant: str) -> pd.Series | None:
    path = RESULTS / f"preds_{stage}_{model}_{variant}.csv"
    return daily_ic(pd.read_csv(path)) if path.exists() else None


def compare(stage: str) -> pd.DataFrame:
    rows = []
    # Architecture check: LSTM vs GRU, same features and setup (baseline variant).
    lstm, gru = _ic(stage, "lstm", "base"), _ic(stage, "gru", "base")
    if lstm is not None and gru is not None:
        rows.append({"model": "lstm", "variant": "base", "vs": "gru base", **ic_diff_ci(lstm, gru)})
    for model in ["lgbm", "gru", "lstm"]:
        base_path = RESULTS / f"preds_{stage}_{model}_base.csv"
        if not base_path.exists():
            continue
        base_ic = daily_ic(pd.read_csv(base_path))
        for path in sorted(RESULTS.glob(f"preds_{stage}_{model}_base+*.csv")):
            variant = path.stem.removeprefix(f"preds_{stage}_{model}_")
            if variant.endswith("_nocovid"):
                continue
            d = ic_diff_ci(daily_ic(pd.read_csv(path)), base_ic)
            rows.append({"model": model, "variant": variant, "vs": "base", **d})
        prices = _ic(stage, model, "prices")  # post-hoc ablation: what the SEC features add
        if prices is not None:
            rows.append({"model": model, "variant": "base", "vs": "prices", **ic_diff_ci(base_ic, prices)})
        for reader, trained in TEST_SWAP.items():
            swap = _ic(stage, model, f"swap+{reader}")
            if swap is None:
                continue
            rows.append({"model": model, "variant": f"swap+{reader}", "vs": "base",
                         **ic_diff_ci(swap, base_ic)})
            own = _ic(stage, model, f"base+{trained}")
            if own is not None:
                rows.append({"model": model, "variant": f"swap+{reader}", "vs": f"base+{trained}",
                             **ic_diff_ci(swap, own)})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / f"compare_{stage}.csv", index=False)
    return out


def news_availability(stage: str) -> pd.DataFrame:
    """Spec "Evals -> News availability". For each news variant, with is_news_available from
    that model's news_daily rows:
      - share: share of stock-days with the flag = 1, by year (over the predicted days)
      - ic_all / ic_avail: news-vs-base change in Rank IC on all stock-days and on flag = 1 only
      - flag_ic: Rank IC of the flag alone (near 0, or it is acting as a size or era signal)
    Writes data/results/news_availability_{stage}.csv."""
    news_path = INTERIM / "news_daily.csv"
    if not news_path.exists():
        return pd.DataFrame()
    news = pd.read_csv(news_path, usecols=["date", "ticker", "model", "is_news_available"])
    news["date"] = news["date"].astype(str)
    rows = []
    for model in ["lgbm", "gru", "lstm"]:
        base_path = RESULTS / f"preds_{stage}_{model}_base.csv"
        if not base_path.exists():
            continue
        base = pd.read_csv(base_path)
        for path in sorted(RESULTS.glob(f"preds_{stage}_{model}_base+*.csv")):
            variant = path.stem.removeprefix(f"preds_{stage}_{model}_")
            if variant.endswith("_nocovid"):
                continue
            news_model = variant.removeprefix("base+")
            flag = news[news["model"] == news_model].drop(columns="model")
            var = pd.read_csv(path)
            keyed = [p.astype({"date": str}).merge(flag, on=["date", "ticker"], how="left")
                     .fillna({"is_news_available": 0}) for p in (var, base)]
            v, b = keyed
            avail = [p[p["is_news_available"] == 1] for p in keyed]
            key = {"model": model, "variant": variant}
            rows.append({**key, "metric": "ic_all", "period": "all",
                         **ic_diff_ci(daily_ic(v), daily_ic(b))})
            rows.append({**key, "metric": "ic_avail", "period": "all",
                         **ic_diff_ci(daily_ic(avail[0]), daily_ic(avail[1]))})
            mean, lo, hi = bootstrap_ci(daily_ic(v, pred="is_news_available"))
            rows.append({**key, "metric": "flag_ic", "period": "all", "value": mean,
                         "ci_low": lo, "ci_high": hi, "significant": bool(lo > 0 or hi < 0)})
            if model == "lgbm":  # the share depends only on the news model and the dates
                share = v.groupby(v["date"].str[:4])["is_news_available"].mean()
                for year, s in [("all", v["is_news_available"].mean()), *share.items()]:
                    rows.append({**key, "metric": "share", "period": year, "value": float(s)})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / f"news_availability_{stage}.csv", index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    stage = "test" if args.test else "val"
    out = compare(stage)
    print(out.round(4).to_string(index=False) if not out.empty else "No news variants to compare yet.")
    avail = news_availability(stage)
    if not avail.empty:
        print("\nNews availability (spec Evals):")
        print(avail.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
