"""Compute agreement metrics between a scored model and the teacher labels.

Owner: Bereket. Spec: product spec, Task 5 (QLoRA agreement on 2023 check set).

Reads:
    data/interim/teacher_labels.csv   (ground truth, from Nati)
    data/interim/news_scores.csv      (model predictions, filtered by --model)

Writes a one-row summary to stdout and to eval_agreement.csv (one row per model and
split; a rerun replaces that row).

Columns: model, split, n, valid_json, sentiment_pearson, sentiment_pearson_relevant,
event_f1, relevance_accuracy.
    sentiment_pearson           over all rows of the split (the spec's number)
    sentiment_pearson_relevant  only rows the teacher marked relevant; the teacher gives
                                ~0 sentiment to off-topic rows, so this one shows how well
                                the model reads tone when the article is about the company
    FinBERT only scores sentiment (spec: event_type empty, relevant = 1 always), so its
    event_f1 and relevance_accuracy are left empty instead of reported as 0 / base rate.

Usage:
    python eval_agreement.py --model llama32_3b_ft --split check
    python eval_agreement.py --model finbert --split check   # sentiment only
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

SENTIMENT_ONLY = {"finbert"}  # models that output sentiment and confidence only


def pearson(a: pd.Series, b: pd.Series) -> float:
    mask = a.notna() & b.notna()
    a, b = a[mask], b[mask]
    if len(a) < 2:
        return float("nan")
    return float(a.corr(b))


def macro_f1(y_true: pd.Series, y_pred: pd.Series, labels: list[str]) -> float:
    f1s = []
    for lab in labels:
        tp = ((y_pred == lab) & (y_true == lab)).sum()
        fp = ((y_pred == lab) & (y_true != lab)).sum()
        fn = ((y_pred != lab) & (y_true == lab)).sum()
        if tp == 0:
            f1s.append(0.0)
            continue
        prec = tp / (tp + fp)
        rec = tp / (tp + fn)
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0)
    return float(sum(f1s) / len(f1s)) if f1s else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="e.g. llama32_3b_ft, llama32_3b_zs, finbert")
    ap.add_argument("--split", default="check", choices=["check", "post", "both"],
                    help="which teacher split to evaluate on")
    ap.add_argument("--labels", type=Path, default=Path("data/interim/teacher_labels.csv"))
    ap.add_argument("--scores", type=Path, default=Path("data/interim/news_scores.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/interim/eval_agreement.csv"))
    args = ap.parse_args()

    labels = pd.read_csv(args.labels)
    scores = pd.read_csv(args.scores)
    scores = scores[scores["model"] == args.model]
    if args.split != "both":
        labels = labels[labels["split"] == args.split]

    m = labels.merge(
        scores, on=["news_id", "ticker"], suffixes=("_true", "_pred"), how="inner"
    )
    if m.empty:
        print(f"No overlap between {args.model} scores and {args.split} split in teacher_labels.")
        return

    n = len(m)
    valid = m["valid_json"].mean() if "valid_json" in m.columns else float("nan")
    sent_r = pearson(m["sentiment_true"], m["sentiment_pred"])
    rel = m[m["relevant_true"] == 1]
    sent_r_rel = pearson(rel["sentiment_true"], rel["sentiment_pred"])
    if args.model in SENTIMENT_ONLY:
        rel_acc = evt_f1 = float("nan")
    else:
        rel_acc = float((m["relevant_true"] == m["relevant_pred"]).mean())
        true_evt = m["event_type_true"].astype("string").fillna("")
        pred_evt = m["event_type_pred"].astype("string").fillna("")
        all_events = sorted((set(true_evt) | set(pred_evt)) - {""})
        evt_f1 = macro_f1(true_evt, pred_evt, all_events)

    print(f"=== {args.model}  on split={args.split}  (n={n}) ===")
    print(f"  Valid-JSON share            : {valid:.3f}")
    print(f"  Sentiment Pearson (spec ≥.80): {sent_r:+.3f}")
    print(f"    ... teacher-relevant rows  : {sent_r_rel:+.3f}  (n={len(rel)})")
    na = "  (not scored by this model)" if args.model in SENTIMENT_ONLY else ""
    print(f"  Event-type macro F1 (spec ≥.70): {evt_f1:.3f}{na}")
    print(f"  Relevance accuracy           : {rel_acc:.3f}{na}")

    row = pd.DataFrame([{
        "model": args.model, "split": args.split, "n": n,
        "valid_json": round(valid, 4),
        "sentiment_pearson": round(sent_r, 4),
        "sentiment_pearson_relevant": round(sent_r_rel, 4),
        "event_f1": round(evt_f1, 4),
        "relevance_accuracy": round(rel_acc, 4),
    }])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():  # replace this model + split's row; keep the others
        old = pd.read_csv(args.out)
        old = old[~((old["model"] == args.model) & (old["split"] == args.split))]
        row = pd.concat([old, row], ignore_index=True)[row.columns]
    row.to_csv(args.out, index=False)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
