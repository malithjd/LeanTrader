# LeanTrader

**A small fine-tuned language model reads financial news to rank S&P 100 stocks, for under 1/7,800 of the cost of a multi-agent LLM trader.**

**Access the fine-tuned Llama news reader:** [HuggingFace](https://huggingface.co/es299/llama32-3b-leantrader)

[![tests](https://github.com/malithjd/LeanTrader/actions/workflows/tests.yml/badge.svg)](https://github.com/malithjd/LeanTrader/actions/workflows/tests.yml)

LeanTrader tests two questions:

1. **Can a fine-tuned Llama 3.2 3B read financial news about as well as much larger models, for far less money?**
2. **Do the news features it produces rank stocks better than prices alone?**

| Question | Answer | Evidence |
|---|---|---|
| 1. Reading quality | **Mostly yes.** Fine-tuning moved the 3B from the weakest language model to the best or tied-best. It meets the sentiment bar on 2025 news (r = 0.800) and misses the event-type bar (F1 0.64–0.67 vs 0.70) | 2,000 held-out teacher-labeled articles |
| 1. Cost | **Yes.** $0.000050 per decision all in: **7,855× cheaper** than TradingAgents ($0.391), 143,662× for scoring alone | 5 logged TradingAgents runs vs full-corpus scoring |
| 2. Ranking | **A small, consistent, not significant gain.** Test Rank IC 0.0450 with 3B news vs 0.0414 without (+0.0036, 95% CI −0.003 to +0.011) | 468 test days, block bootstrap |

A *decision* is one stock on one trading day.

## Results at a glance

### Cost per decision

![Cost per decision on a log scale: TradingAgents $0.391 against the fine-tuned 3B at $5.0e-5 all in and $2.7e-6 for scoring only, with the 50x-cheaper target line](docs/figures/cost_per_decision.jpeg)

Every reader is far below the 50×-cheaper target. FinBERT (run locally, $0) isn't shown on the log scale. Source: `eval_cost.py` over `data/interim/cost_log.csv`.

### Growth of $10,000 in the held-out test period

![Growth of $10,000 from Jan 2025 to Nov 2026 for every ranker and feature set, with SPY and an equal-weight S&P 100 for reference](docs/figures/growth_of_10k_test.png)

| LightGBM (main ranker), Jan 3, 2025 – Nov 17, 2026 | $10,000 became | Cumulative | Annual | Sharpe | Max drawdown |
|---|---|---|---|---|---|
| **Prices + SEC + fine-tuned 3B news** | **$21,431** | **+114.3%** | **49.8%** | 1.92 | **−12.4%** |
| Prices + SEC + FinBERT news | $20,811 | +108.1% | 47.5% | 1.94 | −16.3% |
| Prices + SEC (baseline) | $20,228 | +102.3% | 45.3% | 1.82 | −15.0% |
| Prices only (post-hoc ablation) | $20,087 | +100.9% | 44.8% | 1.82 | −12.8% |
| 3B ranker with gpt-oss-20B news swapped in | $19,188 | +91.9% | 41.3% | 1.68 | −15.4% |
| Equal-weight S&P 100 | $15,291 | +52.9% | 25.3% | — | — |
| SPY | $12,815 | +28.1% | 14.1% | 1.02 | — |

All returns are after 10 bps per trade. **Read them against equal-weight, not SPY.** The universe is today's S&P 100, so survivorship bias lifts every portfolio, including the equal-weight one (see [Limitations](#limitations)). The GRU and LSTM did not benefit from news in a stable way, and the 3B led on Rank IC but not on every portfolio.

### How the backtest invests $10,000

One investor puts the whole sum into the 10 top-ranked stocks and reshuffles the same pot every week. Nothing is added or withdrawn, so gains and losses compound.

1. **Decide** after the 4 pm close on the week's first trading day, using only data available by then. Take the top 10, with at most 3 per sector.
2. **Trade** at the next morning's open, so each stock holds an equal tenth of the portfolio's current value.
3. **Hold** for the week while the weights drift with prices.
4. **Rebalance** the next week: sell stocks that left the top 10, buy new ones, and trim or top up the rest to equal tenths.
5. **Pay** 10 bps on every dollar bought or sold.

The first two test weeks with fine-tuned 3B news:

| Week | Decided | Traded at open | Holdings | After costs |
|---|---|---|---|---|
| 1 | Thu Jan 2, 2025 | Fri Jan 3 | PLTR, AMAT, AVGO, GEV, AMT, LLY, WFC, META, SCHW, UBER, $1,000.00 each | +3.7%: **$10,371** |
| 2 | Mon Jan 6 | Tue Jan 7 | Kept PLTR, AVGO, AMT, LLY, SCHW; sold AMAT, GEV, WFC, META, UBER; bought USB, UNH, MS, AMZN, ADBE; $1,037.10 each | −2.8%: **$10,076** |

The portfolio is always fully invested, with no cash, leverage or shorting. It assumes fractional shares and fills at the open; dividends and splits come through adjusted prices. Turnover averages 62% a week, so costs take about 6% a year at 10 bps; every figure above is after that.

## How it works

![LeanTrader architecture: news, SEC filings and prices become one daily feature table; a ranker (LightGBM, GRU, LSTM comparison) orders the 100 stocks and a rule-based portfolio trades the top 10](docs/leantrader-architecture.png)

Language models only read text. Plain code and a small ranker handle the numbers and the trade.

- **Offline, once:** Gemini 3.8 Flash (the teacher) labels 6,000 articles with four fields: relevant, event type (10 classes), sentiment (−1 to 1) and confidence. It sees text only, never prices. A 100-row hand check agreed on 97/100. Llama 3.2 3B is then fine-tuned on 4,000 of those labels (2018–2022) with QLoRA on one GPU.
- **Daily, every stock:** news is filtered for relevance, de-duplicated and capped at 5 articles per stock-day. The fine-tuned 3B scores each article, and `news_daily.py` rolls the scores up into stock-day features. Prices become 8 factors (momentum, RSI, MACD, volume, 52-week position, volatility), and SEC filings become 12 event flags.
- **Ranking:** LightGBM (main), a GRU over a 60-day window, and an LSTM for comparison predict each stock's 5-day return relative to the day's average, from open t+1 to open t+6.
- **Trading:** the rules in the backtest above.

**The dating rule keeps the backtest honest.** An item counts for day t only if it was public before 4 pm ET that day, and trades fill at the next open. A leakage gate runs before every training run and must flag a planted "tomorrow's return" column.

### Reading quality

Agreement with the teacher on held-out articles: 2023 (check split) / 2025 (post split), 1,000 articles each.

| Reader | Sentiment r | Event-type macro F1 | Relevance accuracy | Usable answers |
|---|---|---|---|---|
| **Llama 3.2 3B, fine-tuned** | **0.733 / 0.800** | **0.641 / 0.668** | **0.913 / 0.855** | 100% / 99.9% |
| gpt-oss-20B, zero-shot | 0.679 / 0.782 | 0.630 / 0.673 | 0.712 / 0.829 | 100% |
| Olmo 3 7B Think, zero-shot | 0.609 / 0.640 | 0.546 / 0.636 | 0.694 / 0.719 | 60.8% / 71.5% |
| Llama 3.2 3B, zero-shot | 0.541 / 0.692 | 0.610 / 0.629 | 0.712 / 0.757 | 99.9% / 99.8% |
| FinBERT | 0.347 / 0.484 | — | — | 100% |

The fine-tuned adapter is on Hugging Face: [`es299/llama32-3b-leantrader`](https://huggingface.co/es299/llama32-3b-leantrader).

### Ranking

Change in mean daily Rank IC against prices + SEC, with 95% block-bootstrap intervals (20-day blocks):

| Ranker | + FinBERT, validation / test | + fine-tuned 3B, validation / test |
|---|---|---|
| **LightGBM** | −0.0023 / −0.0022 | **+0.0026 / +0.0036** |
| GRU | −0.0210 / +0.0030 | −0.0213 / −0.0003 |
| LSTM | −0.0021 / −0.0082 | 0.0000 / +0.0036 |

No interval excludes zero. Swapping gpt-oss-20B's scores into the trained 3B ranker adds nothing (LightGBM test −0.0031). Prices alone rank as well as prices + SEC (test +0.0007 for adding SEC).

### Comparison with TradingAgents

| | [TradingAgents](https://arxiv.org/abs/2412.20138) | LeanTrader |
|---|---|---|
| Who decides | A team of LLM agents (analysts, bull/bear researchers, trader, risk team, fund manager) | LightGBM and fixed rules; one 3B model reads news |
| Evaluation | AAPL, GOOGL, AMZN, Jan 1 – Mar 29, 2024; single point estimates | 100 stocks; 36 months validation + 22.4 months test; 95% intervals |
| Look-ahead checks | Stated, not tested; model cutoffs not discussed | Leakage gate with a planted canary; every reader's cutoff precedes the test |
| Cost per decision | Not reported; our 5 logged runs: $0.391, about 267 s | $0.000050 all in, about 0.025 s |

The returns are not comparable; the cost per decision is. TradingAgents reports far higher returns (23–27% over three months), but on three stocks, one run and no intervals.

## Data

![Kept news articles per month by source, 2018 to 2026: FNSPID to 2023, almost none from Jan to Oct 2024, Massive from Nov 2024 and Alpaca from Apr 2026](docs/figures/kept_news_per_month.jpeg)

| Table | Source | Range |
|---|---|---|
| Prices, SPY | Yahoo Finance (`yfinance`, adjusted) | 2017 – today |
| SEC filings | EDGAR submissions API (8-K, 10-Q, 10-K metadata) | 2018 – today |
| News | FNSPID (2018–2023), Massive (Nov 2024 – Apr 2026), Alpaca (Apr 2026 on), plus public backfill and Nexis Uni for thin ticker-years | 405,018 rows, 241,699 kept |

No free source covers Jan–Oct 2024 (559 kept articles in total), so a coverage flag, `is_news_available`, tells the rankers when the news columns can be trusted. Details on sources, gap-filling and API keys are in [docs/data.md](docs/data.md). Data files are not in git; they are shared through the team folder.

## Limitations

- **Survivorship bias.** The universe is the Sept 2026 S&P 100 for the whole period, which inflates every return. The margin over equal-weight is the fairer measure.
- **The news effect is not significant.** It is consistent in sign for LightGBM but small, and portfolio gains from news reverse between validation (where the 3B variant made the least) and test.
- **The edge is concentrated in 2025.** LightGBM's Rank IC is 0.070 in 2025 and 0.016 in 2026, where the interval includes zero.
- **Thin 2024 news.** Only 27% of 2024 stock-days have enough coverage.
- **Teacher hindsight.** The teacher's knowledge cutoff is probably after Jan 2025, so its 2025 labels may reflect known outcomes; the 3B trained only on 2018–2022 labels.
- **Small cost samples.** Five TradingAgents runs on one day; full-corpus scoring costs are timing-based estimates.
- **Post-hoc ablation.** The prices-only run was added after the test results were seen.

Decisions that changed how the pipeline runs, with their reasons, are logged in [docs/decisions.md](docs/decisions.md).

## Reproduce

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-ml.txt # only for model scripts (FinBERT, Llama, vLLM)
pytest                             # tests needing data files skip until the data is present
```

With the data tables in `data/interim/`:

```bash
python run_pipeline.py --drop-covid          # validation 2022-2024: news features, merge, leakage gate, rankers, comparison
python run_pipeline.py --test --drop-covid   # the single test run, Jan 2025 on (run once)
python rank_lgbm.py --no-sec [--test]        # prices-only ablation
python eval_agreement.py --model llama32_3b_ft --split check   # agreement, one held-out split at a time
python eval_cost.py                          # cost per decision vs TradingAgents
```

Results are written to `data/results/`: `compare_{val,test}.csv`, `ic_*.csv`, `portfolio_*.csv`, `news_availability_*.csv` and the per-variant predictions and trades.

| Step | Script |
|---|---|
| Universe and dating rule | `universe.py`, `dating.py` |
| Prices, SEC filings | `prices.py`, `sec_edgar.py` |
| News | `news.py`, `nexis_import.py` |
| Factors, labels | `factors.py`, `labels.py` |
| Teacher labels, fine-tuning, scoring | `teacher.py`, `news_prompt.py`, `qlora_finetune.py`, `score_news.py`, `finbert_score.py` |
| News features | `news_daily.py` |
| Merge and leakage gate | `merge.py`, `leakage.py`, `tests/test_model_table.py` |
| Rankers and backtest | `walkforward.py`, `rank_lgbm.py`, `rank_gru.py`, `backtest.py`, `evaluate.py`, `metrics.py` |
| Evaluation | `compare.py`, `eval_agreement.py`, `eval_cost.py` |

**Adding a package:** put it in `requirements.txt` (core) or `requirements-ml.txt` (GPU and model packages) with a minimum version, `package>=X.Y`. A test blocks the merge if an import isn't listed, and the automated pull-request review flags it (rules in `CLAUDE.md`). CI runs the tests on Python 3.11–3.14 and on the oldest allowed versions.

## Team

LeanTrader is a Deep Learning course project (Fall 2026).

| Member | Work |
|---|---|
| Malith Jayasinghelage Don | Universe and dating rule, SEC filings, factors and labels, merge and leakage gate, LightGBM, GRU and LSTM rankers, portfolio backtest, test runs |
| Natnael Desta | News pipeline, teacher labels, `news_daily.py`, benchmark runs, label-agreement and cost evaluations, TradingAgents cost runs |
| Bereket Tilahun Shimekit | Prices, FinBERT baseline, LLM scoring harness, QLoRA fine-tuning of Llama 3.2 3B, full-corpus scoring |

## Citation

```bibtex
@misc{leantrader2026,
  title  = {LeanTrader: Cost-Efficient News Reading with a Fine-Tuned Small Language Model for Stock Ranking},
  author = {Jayasinghelage Don, Malith and Desta, Natnael and Tilahun Shimekit, Bereket},
  year   = {2026},
  howpublished = {\url{https://github.com/malithjd/LeanTrader}}
}
```

## References

- Xiao, Y., Sun, E., Luo, D., & Wang, W. (2024). TradingAgents: Multi-Agents LLM Financial Trading Framework. [arXiv:2412.20138](https://arxiv.org/abs/2412.20138).
- Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. *NeurIPS*.
- Araci, D. (2019). FinBERT: Financial Sentiment Analysis with Pre-trained Language Models. arXiv:1908.10063.
- Ding, Q., Shi, H., Guo, J., & Liu, B. (2025). TradExpert: Revolutionizing Trading with Mixture of Expert LLMs. arXiv:2411.00782.
- Gu, S., Kelly, B., & Xiu, D. (2020). Empirical Asset Pricing via Machine Learning. *Review of Financial Studies*, 33(5).

## License

See [LICENSE](LICENSE).
