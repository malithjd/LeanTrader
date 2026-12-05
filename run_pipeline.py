"""One command from news scores to ranker results. Rerun it whenever news changes.

Owner: MJ.

Steps
    1. news_daily.py (Nati), if it exists and news_scores.csv exists: scores -> stock-day features
    2. merge.py: rebuild model_table.csv
    3. Leakage gate (tests/test_model_table.py); stops here if it fails
    4. rank_lgbm.py, rank_gru.py (GRU) and rank_gru.py --cell lstm (LSTM comparison):
       baseline, then one variant per news model found in news_daily.csv
       (tuned on 2022-2024; --test uses the saved configs instead)
    5. --drop-covid: also the robustness run for every variant
    6. compare.py: news vs baseline Rank IC with 95% intervals

Test-only readers (walkforward.TEST_SWAP; decided Dec 4, 2026, see docs/decisions.md):
    gpt-oss-20B scored only Jan 2025 on, so it gets no variant of its own. With --test,
    each ranker also runs once with --news-model llama32_3b_ft --swap-news gpt_oss_20b.

Usage:
    python run_pipeline.py                     # validation, every variant
    python run_pipeline.py --skip-gru          # LightGBM only (fast)
    python run_pipeline.py --drop-covid        # add the COVID-drop runs
    python run_pipeline.py --test --drop-covid # the single test run (Tue Nov 24)
"""

from __future__ import annotations

import argparse
import subprocess
import sys

import pandas as pd

from walkforward import INTERIM, ROOT, TEST_SWAP, run_gate


def sh(*args: str) -> None:
    print(f"\n$ python {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def news_models() -> list[str]:
    path = INTERIM / "news_daily.csv"
    if not path.exists():
        return []
    return sorted(pd.read_csv(path, usecols=["model"])["model"].unique())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--drop-covid", action="store_true")
    ap.add_argument("--skip-gru", action="store_true", help="skip both recurrent rankers")
    ap.add_argument("--skip-lstm", action="store_true", help="skip the LSTM comparison only")
    ap.add_argument("--skip-news-daily", action="store_true")
    args = ap.parse_args()

    if not args.skip_news_daily and (ROOT / "news_daily.py").exists() and (INTERIM / "news_scores.csv").exists():
        sh("news_daily.py")
    sh("merge.py")
    run_gate()

    found = news_models()
    models = [m for m in found if m not in TEST_SWAP]  # rankers train only on these
    swaps = [(TEST_SWAP[m], m) for m in found if m in TEST_SWAP and TEST_SWAP[m] in models]
    print(f"News models in news_daily.csv: {found or 'none (baseline only)'}")
    print(f"Ranker variants: base + {models}; test-time swaps: {swaps if args.test else 'none (test run only)'}")
    rankers = [["rank_lgbm.py"]]
    if not args.skip_gru:
        rankers.append(["rank_gru.py", "--cell", "gru"])
        if not args.skip_lstm:
            rankers.append(["rank_gru.py", "--cell", "lstm"])
    extra = ["--test"] if args.test else []
    for script in rankers:
        for m in [None, *models]:
            news = ["--news-model", m] if m else []
            sh(*script, "--skip-gate", *news, *extra)
            if args.drop_covid:
                sh(*script, "--skip-gate", "--drop-covid", *news, *extra)
        if args.test:
            for trained, reader in swaps:
                sh(*script, "--skip-gate", "--news-model", trained, "--swap-news", reader, "--test")
    sh("compare.py", *extra)


if __name__ == "__main__":
    main()
