"""Command-line entry point: python -m hapaxlegomenon ...  (or: python hapax.py ... / hapax ...)"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from .fetch import expand_inputs, fetch_subtitles
from .grounding import qkey
from .io_csv import load_csv, write_csv
from .llm import LLM
from .pipeline import build_pairs
from .utils import log, safe_name

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="hapax",
        description="HapaxLegomenon: build a University Challenge question/answer CSV from YouTube subtitles.",
    )
    ap.add_argument("inputs", nargs="+", help="YouTube video/playlist/channel URLs and/or local .vtt/.srt/.txt transcripts")
    ap.add_argument("-o", "--output", default="uc_dataset.csv")
    ap.add_argument("--append", action="store_true", help="merge into an existing CSV instead of overwriting")
    ap.add_argument("--base-url", default=os.environ.get("HAPAX_LLM_BASE_URL", DEFAULT_BASE_URL),
                    help="OpenAI-compatible endpoint (mlx_lm.server :8080, LM Studio :1234, Ollama :11434)")
    ap.add_argument("--model", default=os.environ.get("HAPAX_LLM_MODEL"),
                    help="model name sent to the server (required for Ollama; optional for mlx_lm.server/LM Studio)")
    ap.add_argument("--api-key", default=os.environ.get("HAPAX_LLM_API_KEY", ""))
    ap.add_argument("--think", action="store_true", help="let hybrid-reasoning models think first (slower)")
    ap.add_argument("--no-verify", action="store_true", help="skip the LLM review pass (about 2x faster, less accurate)")
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--allow-auto-subs", action="store_true", help="fall back to YouTube auto-captions if no uploaded subtitles")
    ap.add_argument("--cookies-from-browser", default=None, help="chrome / safari / firefox (only if YouTube asks to sign in)")
    ap.add_argument("--title-filter", default=r"university\s+challenge", help="regex on titles when expanding playlists/channels")
    ap.add_argument("--limit", type=int, default=None, help="max videos taken from each playlist/channel")
    ap.add_argument("--workdir", default="hapax_work", help="subtitle cache, LLM cache and audit logs")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    work = Path(args.workdir)
    llm = LLM(args.base_url, args.model, args.api_key, args.think, args.max_tokens, args.timeout, work / "llm_cache")
    out = Path(args.output)
    rows = load_csv(out) if args.append and out.exists() else []
    seen = {qkey(r["question"]) for r in rows}

    inputs = expand_inputs(args.inputs, args.title_filter, args.cookies_from_browser, args.limit)
    if not inputs:
        log("no inputs to process")
        return 2

    failures = 0
    for kind, ref in inputs:
        try:
            if kind == "file":
                label, raw = Path(ref).stem, Path(ref).read_text(encoding="utf-8", errors="replace")
            else:
                label, raw = fetch_subtitles(ref, work / "subs", args.allow_auto_subs, args.cookies_from_browser)
            items = build_pairs(raw, llm, not args.no_verify, label, work / "audit" / f"{safe_name(label)}.jsonl")
            added = 0
            for it in items:
                key = qkey(it["question"])
                if key in seen:
                    continue
                seen.add(key)
                rows.append({"question": it["question"], "answer": it["answer"]})
                added += 1
            write_csv(out, rows)
            log(f"[{label}] +{added} pairs -> {out} (total {len(rows)})")
        except Exception as e:  # keep going with the remaining videos
            failures += 1
            log(f"[{ref}] FAILED: {type(e).__name__}: {e}")

    write_csv(out, rows)
    log(f"done: {len(rows)} pairs in {out}; {failures}/{len(inputs)} inputs failed")
    return 1 if failures == len(inputs) else 0
