"""Turn per-article news scores into one row per (date, ticker, model).

Owner: Nati. Spec: product spec, "news_daily.csv", plus MJ's is_news_available
change (team chat, 2026-11-27).

Inputs (data/interim/):
    news_clean.csv    news.py: decision_date and keep for every (news_id, ticker)
    news_scores.csv   finbert_score.py / score_news.py: one row per (news_id, ticker, model)
    configs/universe.csv for the tickers

Output: data/interim/news_daily.csv, columns COLUMNS in that order. One row for every
trading day from START to the last decision_date in news_clean.csv, every ticker,
every model, so the coverage flag has a value on quiet days too.

Columns
    date               the decision_date (dating.py's 4 pm New York rule)
    has_news           1 if the stock has at least one article that day with keep = 1,
                       relevant = 1 and valid JSON for this model
    is_news_available  1 if the stock had at least 5 kept articles (keep = 1) in the
                       previous 60 trading days, t-60 to t-1. Day t and later never count,
                       so the flag can't leak future news volume. The first 60 trading days
                       have an incomplete window and get 0. Same value for every model.
    n_news             number of those articles (news.py caps kept articles at 5 a day)
    sent_mean          mean sentiment, empty if no news
    sent_conf_wtd      sentiment weighted by confidence, empty if no news
    sent_extreme       the sentiment with the largest absolute value (sign kept), empty if no news
    n_pos, n_neg       articles with sentiment > 0.2 / < -0.2
    sent_mean_5d       mean sentiment of every article in the last 5 trading days, today
                       included; empty if there were none
    evt_*              article counts per event type (FinBERT has no event types: all 0)
    When is_news_available = 0 the four sentiment columns are empty, not 0: a coverage gap
    isn't a neutral day. Counts stay as they are.

Usage:
    python news_daily.py                     # every model in news_scores.csv
    python news_daily.py --models finbert
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from dating import trading_days
from factors import START
from universe import tickers as universe_tickers

ROOT = Path(__file__).resolve().parent
INTERIM = ROOT / "data" / "interim"
NEWS_CSV = INTERIM / "news_clean.csv"
SCORES_CSV = INTERIM / "news_scores.csv"
OUT_CSV = INTERIM / "news_daily.csv"

AVAIL_WINDOW = 60  # trading days before t
AVAIL_MIN_ARTICLES = 5
SENT_WINDOW = 5  # trading days, today included
POS, NEG = 0.2, -0.2

EVENT_COLS = {  # news_daily column -> event_type from news_prompt.EVENT_TYPES
    "evt_earnings": "earnings",
    "evt_guidance": "guidance",
    "evt_analyst": "analyst_rating",
    "evt_mna": "m_and_a",
    "evt_legal": "legal_regulatory",
    "evt_management": "management",
    "evt_capital": "capital_return",
}
SENT_COLS = ["sent_mean", "sent_conf_wtd", "sent_extreme", "sent_mean_5d"]
COUNT_COLS = ["has_news", "is_news_available", "n_news", "n_pos", "n_neg", *EVENT_COLS]
COLUMNS = ["date", "ticker", "model", "has_news", "is_news_available", "n_news",
           "sent_mean", "sent_conf_wtd", "sent_extreme", "n_pos", "n_neg", "sent_mean_5d",
           *EVENT_COLS]


def news_available(news: pd.DataFrame, days: pd.DatetimeIndex, tickers: list[str]) -> pd.DataFrame:
    """is_news_available for every (date, ticker) in days x tickers.

    news: rows with ticker, decision_date, keep. Only keep = 1 rows count.
    Returns columns date (Timestamp), ticker, is_news_available (0/1).
    """
    kept = news[news["keep"] == 1]
    counts = (kept.assign(date=pd.to_datetime(kept["decision_date"]))
              .groupby(["date", "ticker"]).size()
              .unstack("ticker")
              .reindex(index=days, columns=tickers)
              .fillna(0))
    # Sum over t-60 .. t-1: the 60 days ending yesterday. An incomplete window gives NaN -> 0.
    past = counts.rolling(AVAIL_WINDOW, min_periods=AVAIL_WINDOW).sum().shift(1)
    flag = (past >= AVAIL_MIN_ARTICLES).astype("int64")
    flag.index.name, flag.columns.name = "date", "ticker"
    return flag.stack().rename("is_news_available").reset_index()


def daily_features(scored: pd.DataFrame, days: pd.DatetimeIndex, tickers: list[str]) -> pd.DataFrame:
    """Per (date, ticker) features for one model, on the full days x tickers grid.

    scored: that model's usable articles (keep = 1, relevant = 1, valid JSON) with
    date (Timestamp), ticker, sentiment, confidence, event_type.
    """
    s = scored.assign(
        sc=scored["sentiment"] * scored["confidence"],
        pos=(scored["sentiment"] > POS).astype("int64"),
        neg=(scored["sentiment"] < NEG).astype("int64"),
        abs_sent=scored["sentiment"].abs(),
    )
    for col, evt in EVENT_COLS.items():
        s[col] = (s["event_type"] == evt).astype("int64")

    g = s.groupby(["date", "ticker"])
    day = g.agg(n_news=("sentiment", "size"), sent_sum=("sentiment", "sum"),
                sc_sum=("sc", "sum"), conf_sum=("confidence", "sum"),
                n_pos=("pos", "sum"), n_neg=("neg", "sum"),
                **{c: (c, "sum") for c in EVENT_COLS})
    day["sent_extreme"] = s.loc[g["abs_sent"].idxmax(), ["date", "ticker", "sentiment"]] \
        .set_index(["date", "ticker"])["sentiment"]

    grid = pd.MultiIndex.from_product([days, tickers], names=["date", "ticker"])
    day = day.reindex(grid)
    zero_cols = ["n_news", "sent_sum", "sc_sum", "conf_sum", "n_pos", "n_neg", *EVENT_COLS]
    day[zero_cols] = day[zero_cols].fillna(0)

    has = day["n_news"] > 0
    day["has_news"] = has.astype("int64")
    day["sent_mean"] = (day["sent_sum"] / day["n_news"]).where(has)
    day["sent_conf_wtd"] = (day["sc_sum"] / day["conf_sum"]).where(has & (day["conf_sum"] > 0))

    # Last 5 trading days, today included, per ticker: sum of sentiments / number of articles.
    # The grid is date-major, so each ticker's rows are already in date order.
    def last5(col: str) -> pd.Series:
        return day.groupby(level="ticker")[col].transform(
            lambda x: x.rolling(SENT_WINDOW, min_periods=1).sum())
    n5 = last5("n_news")
    day["sent_mean_5d"] = last5("sent_sum") / n5.where(n5 > 0)

    out = day.reset_index()
    return out[["date", "ticker", "has_news", "n_news", "sent_mean", "sent_conf_wtd",
                "sent_extreme", "n_pos", "n_neg", "sent_mean_5d", *EVENT_COLS]]


def build_news_daily(news: pd.DataFrame, scores: pd.DataFrame, tickers: list[str],
                     start: str = START, end: str | None = None,
                     models: list[str] | None = None) -> pd.DataFrame:
    """news_daily for every model; returns COLUMNS with date as YYYY-MM-DD text."""
    end = end or news["decision_date"].max()
    days = trading_days(start, end)
    avail = news_available(news, days, tickers)

    kept = news.loc[news["keep"] == 1, ["news_id", "ticker", "decision_date"]]
    usable = scores[(scores["relevant"] == 1) & (scores["valid_json"] == 1)]
    usable = usable.merge(kept, on=["news_id", "ticker"], how="inner", validate="many_to_one")
    usable = usable.assign(date=pd.to_datetime(usable["decision_date"]))
    usable = usable[usable["date"].isin(days) & usable["ticker"].isin(tickers)]

    frames = []
    for model in models or sorted(scores["model"].unique()):
        f = daily_features(usable[usable["model"] == model], days, tickers)
        frames.append(f.assign(model=model))
    out = pd.concat(frames, ignore_index=True).merge(avail, on=["date", "ticker"], how="left",
                                                     validate="many_to_one")

    out.loc[out["is_news_available"] == 0, SENT_COLS] = np.nan
    out[COUNT_COLS] = out[COUNT_COLS].astype("int64")
    out[SENT_COLS] = out[SENT_COLS].astype("float64").round(6)
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    return out[COLUMNS].sort_values(["model", "date", "ticker"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build data/interim/news_daily.csv")
    ap.add_argument("--models", nargs="+", help="default: every model in news_scores.csv")
    ap.add_argument("--end", help="last date (default: last decision_date in news_clean.csv)")
    args = ap.parse_args()

    for p in (NEWS_CSV, SCORES_CSV):
        if not p.exists():
            raise SystemExit(f"{p} not found.")
    news = pd.read_csv(NEWS_CSV, usecols=["news_id", "ticker", "decision_date", "keep"],
                       dtype={"ticker": str})
    scores = pd.read_csv(SCORES_CSV, usecols=["news_id", "ticker", "model", "relevant", "event_type",
                                              "sentiment", "confidence", "valid_json"],
                         dtype={"ticker": str, "event_type": str})

    kept = news[news["keep"] == 1]
    for model, grp in scores.groupby("model"):
        missing = len(kept) - grp.merge(kept, on=["news_id", "ticker"]).shape[0]
        if missing:
            print(f"warn: {model}: {missing:,} kept articles in news_clean.csv have no score yet")

    out = build_news_daily(news, scores, universe_tickers(), end=args.end, models=args.models)
    out.to_csv(OUT_CSV, index=False)

    print(f"Wrote {len(out):,} rows to {OUT_CSV}")
    print(f"Dates {out['date'].min()} to {out['date'].max()}, {out['ticker'].nunique()} tickers, "
          f"models {sorted(out['model'].unique())}")
    one = out[out["model"] == out["model"].iloc[0]]
    print(f"is_news_available = 1 on {one['is_news_available'].mean():.0%} of stock-days; by year:")
    print(one.groupby(one["date"].str[:4])["is_news_available"].mean().map("{:.0%}".format).to_string())
    for model, grp in out.groupby("model"):
        blank = ((grp["has_news"] == 1) & (grp["is_news_available"] == 0)).sum()
        print(f"{model}: has_news on {grp['has_news'].mean():.1%} of stock-days; "
              f"{blank:,} news days blanked by the coverage flag")


if __name__ == "__main__":
    main()
