"""Score news with any of the LeanTrader LLMs through the SHARED prompt and schema.

Owner: Bereket. Spec: product spec, "LLM scoring harness" (Task 4).

Every text model reads the identical system prompt (news_prompt.SYSTEM_PROMPT) and
returns the identical JSON schema (news_prompt.STUDENT_SCHEMA), so agreement and
Rank-IC comparisons between models are apples-to-apples.

Supported models (pass with --model):
    llama32_3b_zs    meta-llama/Llama-3.2-3B-Instruct          zero-shot baseline
    llama32_3b_ft    Llama-3.2-3B-Instruct + LoRA adapter      Bereket's fine-tune
    gpt_oss_20b      openai/gpt-oss-20b                        benchmark zero-shot
    olmo3_7b_think   allenai/Olmo-3-7B-Think                   benchmark zero-shot
    qwen_tiny        Qwen/Qwen2.5-0.5B-Instruct                for the smoke test only

Notes:
    - Two backends, same CSV output:
        transformers (default): portable (CUDA / MPS / CPU), one row at a time.
                     --load-4bit fits Llama 3B on a 6 GB card.
        vllm:        CUDA only, scores a chunk of rows at once. Use it for the thinking
                     models (gpt-oss, Olmo) and full production runs: one row at a time,
                     2,048-token reasoning replies take hours. latency_ms is then the
                     chunk's wall time divided by its rows.
    - Model settings (MODEL_SETTINGS, from the spec): gpt-oss runs with reasoning effort
      low; Olmo 3 Think is capped at 2,048 output tokens and a cut-off reply counts as a
      failure (valid_json = 0, no retry). Same for gpt-oss.
    - Replies are read from the LAST JSON object in the text, so a thinking model's
      reasoning before its answer doesn't matter.
    - Resumable: on restart, skips rows already written for the same --model.
    - JSON schema is enforced with a strict `parse_labels`; invalid replies are
      retried once and, if still bad, logged with valid_json=0 and zero-valued fields.
    - --eval-set scores only the 2,000 evaluation rows (teacher_labels.csv splits
      check + post), for the benchmark and agreement evals.
    - cost_log.csv: n_stock_days counts distinct (ticker, decision_date); pass
      --gpu-hourly-usd so a rented GPU's price is logged for the cost eval.

Usage:
    # 50-row smoke per the spec (for each of the 3 benchmark models + the fine-tune):
    python score_news.py --model llama32_3b_zs   --limit 50
    python score_news.py --model gpt_oss_20b     --limit 50
    python score_news.py --model olmo3_7b_think  --limit 50
    python score_news.py --model llama32_3b_ft   --limit 50 --adapter path/to/lora

    # Benchmarks on the 2,000 eval rows (Nati), on a rented GPU:
    python score_news.py --model llama32_3b_zs  --eval-set --backend vllm --gpu-hourly-usd 0.80
    python score_news.py --model gpt_oss_20b    --eval-set --backend vllm --gpu-hourly-usd 0.80
    python score_news.py --model olmo3_7b_think --eval-set --backend vllm --gpu-hourly-usd 0.80
    # Llama 3B on a small local card instead:
    python score_news.py --model llama32_3b_zs  --eval-set --load-4bit

    # Full production run (Task 6, after fine-tune), on CUDA:
    python score_news.py --model llama32_3b_ft --adapter hf://user/llama32-3b-leantrader
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import sys
import time
import uuid
from datetime import date
from pathlib import Path

import pandas as pd

from news_prompt import SYSTEM_PROMPT, format_input, parse_labels

ROOT = Path(__file__).resolve().parent
IN_PATH = ROOT / "data" / "interim" / "news_clean.csv"
OUT_PATH = ROOT / "data" / "interim" / "news_scores.csv"
COST_PATH = ROOT / "data" / "interim" / "cost_log.csv"

# Map our short tag -> (HF model id, kwargs). The id stays loadable from the Hub;
# a local path also works ("--base-path ./models/llama-3.2-3b").
MODEL_IDS = {
    "llama32_3b_zs":   "meta-llama/Llama-3.2-3B-Instruct",
    "llama32_3b_ft":   "meta-llama/Llama-3.2-3B-Instruct",    # + --adapter
    "gpt_oss_20b":     "openai/gpt-oss-20b",
    "olmo3_7b_think":  "allenai/Olmo-3-7B-Think",
    "qwen_tiny":       "Qwen/Qwen2.5-0.5B-Instruct",          # smoke test only
}

SCORE_COLS = [
    "news_id", "ticker", "model",
    "relevant", "event_type", "sentiment", "confidence",
    "valid_json", "latency_ms", "in_tokens", "out_tokens",
]
COST_COLS = [
    "run_id", "run_date", "owner", "model", "stage",
    "n_rows", "n_stock_days", "wall_seconds",
    "gpu_type", "gpu_hourly_usd", "api_cost_usd",
    "in_tokens", "out_tokens",
]

LABELS_PATH = ROOT / "data" / "interim" / "teacher_labels.csv"
EVAL_SPLITS = ("check", "post")  # the 2,000 evaluation rows

# Per-model generation settings (spec, "LLM scoring harness"). Thinking models need room to
# reason before the JSON; a reply cut off at the cap counts as a failure.
DEFAULT_MAX_NEW_TOKENS = 128
MODEL_SETTINGS = {
    "gpt_oss_20b":    {"max_new_tokens": 2048, "reasoning_effort": "low", "cutoff_fails": True},
    "olmo3_7b_think": {"max_new_tokens": 2048, "cutoff_fails": True},
}

CHUNK = {"transformers": 25, "vllm": 256, "dry": 25}  # rows per write / per vLLM batch
MAX_RETRIES = 1  # one retry on invalid JSON, then give up for that row
RETRY_NUDGE = "\n\nReturn ONLY the JSON object, no prose."


# --- data IO ----------------------------------------------------------------


def _eval_keys(labels_path: Path | None = None) -> pd.DataFrame:
    """(news_id, ticker) of the 2,000 evaluation rows: teacher_labels.csv splits check + post."""
    labels_path = labels_path or LABELS_PATH
    if not labels_path.exists():
        raise SystemExit(f"{labels_path} not found. Get teacher_labels.csv from the team drive.")
    lab = pd.read_csv(labels_path, usecols=["news_id", "ticker", "split"], dtype={"ticker": str})
    return lab.loc[lab["split"].isin(EVAL_SPLITS), ["news_id", "ticker"]]


def _load_news(path: Path, limit: int | None, keys: pd.DataFrame | None = None) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"{path} not found. Pull news_clean.csv from the team drive.")
    df = pd.read_csv(path, low_memory=False, dtype={"ticker": str})
    need = {"news_id", "ticker", "title", "summary", "company", "keep"}
    missing = need - set(df.columns)
    if missing:
        raise SystemExit(f"{path} missing columns: {sorted(missing)}")
    df = df[df["keep"] == 1].copy()
    if keys is not None:
        df = df.merge(keys, on=["news_id", "ticker"], how="inner", validate="one_to_one")
        if len(df) != len(keys):
            print(f"warn: {len(keys) - len(df):,} of {len(keys):,} requested rows are not kept "
                  f"news in {path.name}")
    df["title"] = df["title"].fillna("")
    df["summary"] = df["summary"].fillna("")
    df["company"] = df["company"].fillna(df["ticker"])
    if limit is not None:
        df = df.head(limit)
    return df.reset_index(drop=True)


def _done_keys(path: Path, model_tag: str) -> set[tuple[int, str]]:
    if not path.exists():
        return set()
    try:
        done = pd.read_csv(path, usecols=["news_id", "ticker", "model"])
    except Exception:
        return set()
    done = done[done["model"] == model_tag]
    return set(zip(done["news_id"].astype("int64"), done["ticker"].astype(str)))


def _append_chunk(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=SCORE_COLS)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def _append_cost(row: dict) -> None:
    COST_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])[COST_COLS]
    df.to_csv(COST_PATH, mode="a", header=not COST_PATH.exists(), index=False)


# --- prompt + JSON extraction ----------------------------------------------


def _user_message(row) -> str:
    return format_input(row.ticker, row.company, row.title, row.summary)


# Show the object's shape with curly braces. The old hint listed the field names as a JSON
# list ["relevant", ...], and Llama 3.2 3B copied the square brackets (76% invalid replies).
SCHEMA_HINT = (
    "Reply with ONE JSON object only, no prose, in exactly this form: "
    '{"relevant": true or false, "event_type": "<one of the categories above>", '
    '"sentiment": <number from -1 to 1>, "confidence": <number from 0 to 1>}'
)
_DECODER = json.JSONDecoder()


def _extract_labels(text: str) -> tuple[dict, bool]:
    """Take the LAST JSON object in a reply that passes parse_labels.

    Thinking models (gpt-oss, Olmo Think) reason before they answer, and the reasoning can
    contain braces or draft JSON; the answer comes last.
    """
    s = text or ""
    for start in reversed([m.start() for m in re.finditer(r"\{", s)]):
        try:
            obj, _ = _DECODER.raw_decode(s, start)
            return parse_labels(json.dumps(obj)), True
        except (ValueError, TypeError):  # JSONDecodeError is a ValueError
            continue
    return _empty_labels(), False


def _empty_labels() -> dict:
    return {"relevant": 0, "event_type": "", "sentiment": 0.0, "confidence": 0.0}


# --- backends ---------------------------------------------------------------


class TransformersBackend:
    """Portable backend (CUDA/MPS/CPU), one row at a time."""

    def __init__(self, model_id: str, adapter: str | None, max_new_tokens: int,
                 base_path: str | None, reasoning_effort: str | None = None,
                 load_4bit: bool = False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if torch.cuda.is_available():
            self.device = "cuda"
            dtype = torch.float16
        elif torch.backends.mps.is_available():
            self.device = "mps"
            dtype = torch.float16
        else:
            self.device = "cpu"
            dtype = torch.float32

        src = base_path or model_id
        self.tok = AutoTokenizer.from_pretrained(src)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        if load_4bit:
            if self.device != "cuda":
                raise SystemExit("--load-4bit needs a CUDA GPU (bitsandbytes).")
            from transformers import BitsAndBytesConfig
            quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                       bnb_4bit_compute_dtype=torch.float16)
            self.model = AutoModelForCausalLM.from_pretrained(
                src, quantization_config=quant, device_map={"": 0}).eval()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(src, dtype=dtype).to(self.device).eval()

        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
            self.model = self.model.eval()

        self.gpu_type = torch.cuda.get_device_name(0) if self.device == "cuda" else self.device
        if load_4bit:
            self.gpu_type += " (4-bit)"
        self.max_new_tokens = max_new_tokens
        self.template_kwargs = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
        self.torch = torch

    def one(self, user_text: str) -> tuple[str, int, int, float, bool]:
        """Generate a reply. Returns (text, in_tokens, out_tokens, latency_s, cut_off)."""
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT + "\n\n" + SCHEMA_HINT},
            {"role": "user", "content": user_text},
        ]
        enc = self.tok.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt",
            return_dict=True, **self.template_kwargs,
        )
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        in_tokens = int(input_ids.shape[-1])
        t0 = time.perf_counter()
        with self.torch.no_grad():
            out = self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tok.pad_token_id,
            )
        latency = time.perf_counter() - t0
        gen = out[0, input_ids.shape[-1]:]
        out_tokens = int(gen.shape[-1])
        cut_off = out_tokens >= self.max_new_tokens and int(gen[-1]) != self.tok.eos_token_id
        text = self.tok.decode(gen, skip_special_tokens=True)
        return text, in_tokens, out_tokens, latency, cut_off

    def many(self, user_texts: list[str]) -> list[tuple[str, int, int, float, bool]]:
        return [self.one(t) for t in user_texts]


class VLLMBackend:
    """vLLM on CUDA: a whole chunk of rows per call. Greedy decoding, like transformers."""

    def __init__(self, model_id: str, adapter: str | None, max_new_tokens: int,
                 base_path: str | None, reasoning_effort: str | None = None):
        import torch
        from vllm import LLM, SamplingParams

        if not torch.cuda.is_available():
            raise SystemExit("--backend vllm needs a CUDA GPU.")
        lora = {"enable_lora": True, "max_lora_rank": 64} if adapter else {}
        self.llm = LLM(model=base_path or model_id, max_model_len=4096, seed=0, **lora)
        self.params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
        self.lora = None
        if adapter:
            from vllm.lora.request import LoRARequest
            self.lora = LoRARequest("adapter", 1, adapter)
        self.template_kwargs = {"reasoning_effort": reasoning_effort} if reasoning_effort else None
        self.gpu_type = torch.cuda.get_device_name(0)
        self.device = "cuda"

    def many(self, user_texts: list[str]) -> list[tuple[str, int, int, float, bool]]:
        convs = [[{"role": "system", "content": SYSTEM_PROMPT + "\n\n" + SCHEMA_HINT},
                  {"role": "user", "content": t}] for t in user_texts]
        t0 = time.perf_counter()
        outs = self.llm.chat(convs, self.params, use_tqdm=False, lora_request=self.lora,
                             chat_template_kwargs=self.template_kwargs)
        each = (time.perf_counter() - t0) / max(len(user_texts), 1)
        return [(o.outputs[0].text, len(o.prompt_token_ids), len(o.outputs[0].token_ids), each,
                 o.outputs[0].finish_reason == "length") for o in outs]


class DryRunBackend:
    """Mocked backend for structure checks. Always returns the same valid JSON."""

    def __init__(self, *args, **kwargs):
        self.device = "cpu"
        self.gpu_type = "dry-run"

    def one(self, user_text: str) -> tuple[str, int, int, float, bool]:
        reply = ('{"relevant": true, "event_type": "earnings", '
                 '"sentiment": 0.25, "confidence": 0.6}')
        return reply, len(user_text) // 4, 20, 0.001, False

    def many(self, user_texts: list[str]) -> list[tuple[str, int, int, float, bool]]:
        return [self.one(t) for t in user_texts]


# --- main scoring loop ------------------------------------------------------


def _score_chunk(backend, rows: pd.DataFrame, model_tag: str, cutoff_fails: bool) -> list[dict]:
    """Score one chunk; rows whose reply isn't valid JSON (and wasn't cut off) get one retry."""
    texts = [_user_message(r) for r in rows.itertuples(index=False)]

    def read(reply):
        text, n_in, n_out, lat, cut = reply
        labels, ok = _extract_labels(text)
        if cut and cutoff_fails:
            labels, ok = _empty_labels(), False
        return {"labels": labels, "ok": ok, "cut": cut, "in": n_in, "out": n_out, "lat": lat}

    res = [read(r) for r in backend.many(texts)]
    redo = [i for i, r in enumerate(res) if not r["ok"] and not r["cut"]] if MAX_RETRIES else []
    if redo:
        for i, reply in zip(redo, backend.many([texts[i] + RETRY_NUDGE for i in redo])):
            again = read(reply)
            if again["ok"]:
                res[i]["labels"], res[i]["ok"] = again["labels"], True
            res[i]["in"] += again["in"]
            res[i]["out"] += again["out"]
            res[i]["lat"] += again["lat"]

    return [{
        "news_id": int(row.news_id),
        "ticker": str(row.ticker),
        "model": model_tag,
        "relevant": int(r["labels"]["relevant"]),
        "event_type": r["labels"]["event_type"],
        "sentiment": float(r["labels"]["sentiment"]),
        "confidence": float(r["labels"]["confidence"]),
        "valid_json": int(r["ok"]),
        "latency_ms": int(r["lat"] * 1000),
        "in_tokens": int(r["in"]),
        "out_tokens": int(r["out"]),
    } for row, r in zip(rows.itertuples(index=False), res)]


def _stock_days(df: pd.DataFrame) -> int:
    """Decisions covered: distinct (ticker, decision_date); tickers alone if there's no date."""
    if "decision_date" in df.columns:
        return int(len(df[["ticker", "decision_date"]].drop_duplicates()))
    return int(df["ticker"].nunique())


def score(model_tag: str, limit: int | None, out_path: Path, adapter: str | None,
          max_new_tokens: int | None, dry_run: bool, base_path: str | None,
          backend_name: str = "transformers", load_4bit: bool = False,
          eval_set: bool = False, gpu_hourly_usd: float = 0.0,
          in_path: Path | None = None) -> None:
    settings = MODEL_SETTINGS.get(model_tag, {})
    max_new_tokens = max_new_tokens or settings.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS)
    cutoff_fails = settings.get("cutoff_fails", False)

    df = _load_news(in_path or IN_PATH, limit, _eval_keys() if eval_set else None)
    if df.empty:
        print("No rows to score.")
        return

    done = _done_keys(out_path, model_tag)
    if done:
        keys = list(zip(df["news_id"].astype("int64"), df["ticker"].astype(str)))
        mask = [k not in done for k in keys]
        skipped = len(df) - sum(mask)
        if skipped:
            print(f"Resuming: {skipped:,} rows already scored, {sum(mask):,} to go.")
        df = df[mask].reset_index(drop=True)
    if df.empty:
        print("Everything already scored.")
        return

    if dry_run:
        backend, backend_name = DryRunBackend(), "dry"
    elif backend_name == "vllm":
        backend = VLLMBackend(MODEL_IDS[model_tag], adapter=adapter, max_new_tokens=max_new_tokens,
                              base_path=base_path, reasoning_effort=settings.get("reasoning_effort"))
    else:
        backend = TransformersBackend(
            MODEL_IDS[model_tag], adapter=adapter, max_new_tokens=max_new_tokens,
            base_path=base_path, reasoning_effort=settings.get("reasoning_effort"),
            load_4bit=load_4bit,
        )
    print(f"Model={model_tag}  backend={backend_name}  gpu={backend.gpu_type}  "
          f"max_new_tokens={max_new_tokens}  rows={len(df):,}")

    tot_in = tot_out = bad = cut = 0
    t0 = time.perf_counter()
    step = CHUNK[backend_name]
    for start in range(0, len(df), step):
        rows = df.iloc[start:start + step]
        out = _score_chunk(backend, rows, model_tag, cutoff_fails)
        _append_chunk(out_path, out)
        tot_in += sum(r["in_tokens"] for r in out)
        tot_out += sum(r["out_tokens"] for r in out)
        bad += sum(1 - r["valid_json"] for r in out)
        i = start + len(rows)
        rate = i / max(time.perf_counter() - t0, 1e-6)
        eta = (len(df) - i) / rate if rate else 0
        print(f"  [{i:>6d}/{len(df)}]  {rate:4.1f} rows/s  eta {eta/60:5.1f} min  "
              f"bad_json={bad}", flush=True)
    wall = time.perf_counter() - t0

    _append_cost({
        "run_id": uuid.uuid4().hex[:8],
        "run_date": date.today().isoformat(),
        "owner": os.environ.get("USER", getpass.getuser()),
        "model": model_tag,
        "stage": "score",
        "n_rows": len(df),
        "n_stock_days": _stock_days(df),
        "wall_seconds": round(wall, 2),
        "gpu_type": backend.gpu_type,
        "gpu_hourly_usd": gpu_hourly_usd,
        "api_cost_usd": 0.0,
        "in_tokens": int(tot_in),
        "out_tokens": int(tot_out),
    })
    print(f"\nScored {len(df):,} rows in {wall:.1f}s ({len(df)/wall:.1f}/s). "
          f"bad_json={bad}  ({bad/len(df):.1%})")
    if gpu_hourly_usd:
        print(f"GPU cost ~ ${gpu_hourly_usd * wall / 3600:.2f} "
              f"(${gpu_hourly_usd * wall / 3600 / _stock_days(df):.5f} per stock-day)")


# --- cli --------------------------------------------------------------------


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="LLM news scoring harness (Task 4).")
    ap.add_argument("--model", required=True, choices=sorted(MODEL_IDS))
    ap.add_argument("--adapter", help="Local path or HF id of a LoRA adapter (llama32_3b_ft)")
    ap.add_argument("--base-path", help="Local path to the base model weights (skip HF download)")
    ap.add_argument("--limit", type=int, help="Score only this many rows (smoke test)")
    ap.add_argument("--max-new-tokens", type=int,
                    help=f"default: per model (MODEL_SETTINGS), else {DEFAULT_MAX_NEW_TOKENS}")
    ap.add_argument("--input", type=Path, default=IN_PATH,
                    help="news file to score (default: data/interim/news_clean.csv)")
    ap.add_argument("--output", type=Path, default=OUT_PATH,
                    help="Scores CSV (default: data/interim/news_scores.csv)")
    ap.add_argument("--backend", choices=["transformers", "vllm"], default="transformers")
    ap.add_argument("--load-4bit", action="store_true",
                    help="transformers backend: load in 4-bit (bitsandbytes) for small GPUs")
    ap.add_argument("--eval-set", action="store_true",
                    help="score only the 2,000 eval rows (teacher_labels.csv check + post)")
    ap.add_argument("--gpu-hourly-usd", type=float, default=0.0,
                    help="rental price of the GPU, logged to cost_log.csv")
    ap.add_argument("--dry-run", action="store_true",
                    help="Mock backend: proves structure without loading a model")
    a = ap.parse_args()
    if a.model == "llama32_3b_ft" and not a.adapter:
        sys.exit("--adapter is required for llama32_3b_ft")
    score(a.model, a.limit, a.output, a.adapter, a.max_new_tokens, a.dry_run, a.base_path,
          backend_name=a.backend, load_4bit=a.load_4bit, eval_set=a.eval_set,
          gpu_hourly_usd=a.gpu_hourly_usd, in_path=a.input)
