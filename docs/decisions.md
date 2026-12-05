# Decisions

Changes to how the pipeline runs that the spec doesn't spell out, with the reason for each. Newest first.

## 2026-12-05: post-hoc "prices only" ablation, LightGBM only (MJ)

**What changed**
- `walkforward.py`: `feature_cols(..., no_sec=True)` returns the price factors only, without the 12 SEC columns. `variant_name(..., no_sec=True)` names the variant `prices`. It can't be combined with a news model.
- `rank_lgbm.py`: a new option, `--no-sec`. It tunes on 2022–2024 as usual, then `--test --no-sec` runs it once on the test period.
- `compare.py`: a row `base` vs `prices`, which shows the change in Rank IC from adding the SEC features, with its 95% interval.
- `tests/test_rankers.py`: a test that the variant has no SEC columns and refuses a news model.

**Why:** the baseline is prices + SEC, so the results never showed what the SEC filing features add on their own. This ablation answers that. It uses LightGBM only, the main ranker, which keeps it to about 15 minutes.

**When and how to report it:** it was added on Dec 5, *after* the single test run of Dec 4 had been seen. It isn't one of the spec's planned variants. The report must call it a post-hoc ablation. It was tuned on validation only and run on the test period once, like every other variant. No earlier result changes.

**Impact on others:** none.

## 2026-12-04: gpt-oss-20B is a test-time swap, not its own ranker (MJ)

**What changed**
- `walkforward.py`: `TEST_SWAP = {"gpt_oss_20b": "llama32_3b_ft"}` marks gpt-oss-20B as a test-only reader. A ranker can't train on it: `check_trainable` refuses. `swap_news()` builds the table the swap run predicts on.
- `rank_lgbm.py`, `rank_gru.py` (GRU and LSTM): a new option, `--swap-news gpt_oss_20b`, for the test run only and only with `--news-model llama32_3b_ft`. The ranker is trained exactly as in the fine-tuned 3B variant, with the same saved config, folds and seeds. At prediction time, its news columns come from gpt-oss-20B from 2025-01-01 on. For the GRU and LSTM, the swapped columns are scaled with the trained ranker's own statistics. Results are saved as variant `swap+gpt_oss_20b`.
- `run_pipeline.py`: validation trains `base`, `base+finbert` and `base+llama32_3b_ft` only. `--test` also runs the swap once per ranker.
- `compare.py`: in the test run, the swap is compared with `base` and with `base+llama32_3b_ft`.
- `tests/test_rankers.py`: tests that the swap only touches dates from 2025 on, needs matching rows, and can't run outside the test run.

**Why**
- By design, gpt-oss-20B scored only the test-period news, Jan 2025 on: 45,362 articles. This is the spec's stretch item, and scoring all 241,699 kept articles would have cost too much.
- Without this change, the pipeline would have trained a "gpt-oss" ranker on 2018–2024, where its news columns are all empty. That ranker is the baseline under another name. Its test result would mean "a ranker that never saw this news ignores it." That's about the setup, not about gpt-oss, and it would have cost a quarter more runtime.
- The spec already asks for the swap: "variant 3's ranker with gpt-oss-20B scores swapped in at test time. The output schema is the same, so this shows what a bigger reader adds at its cost." The swap keeps everything fixed except the news reader: same ranker, stocks, days and labels. So `swap+gpt_oss_20b` vs `base+llama32_3b_ft` measures the reader alone.

**Limits to state in the report**
- The ranker learned what the 3B's scores mean, not gpt-oss's. If gpt-oss is calibrated differently (it's more extreme, or uses different event types), the swap understates what gpt-oss could do with a ranker trained on it. That ranker would need gpt-oss scores for 2018–2024.
- GRU/LSTM: a 60-day window early in Jan 2025 reaches back into Dec 2024. There it holds the 3B's news, because gpt-oss has none before 2025.

**Impact on others:** none. No change to `news_scores.csv`, `news_daily.csv`, `eval_agreement.csv` or the cost logs. Nobody reruns anything.

## 2026-12-04: `is_news_available` goes into the model table (MJ)

**What changed:** `merge.py` adds `is_news_available` to the news columns, right after `has_news` (spec order). A stock-day with no `news_daily` row gets 0. `compare.py` adds the spec's news-availability eval in `data/results/news_availability_{stage}.csv`:
- the share of flagged stock-days by year
- news-vs-base Rank IC on all days and on flagged days only
- the Rank IC of the flag alone

`requirements.txt` adds `scipy>=1.18`, since pandas' Spearman in `tests/test_rankers.py` needs it.

**Why:** Nati's `news_daily.py` (PR #18) writes the flag, but the model table dropped it. Without it, the rankers can't tell a coverage gap (most of 2024: 27% flagged) from a quiet news day. The spec lists this as an open item for MJ.

**Impact on others:** none. Only the model table, the rankers and the evals read it.
