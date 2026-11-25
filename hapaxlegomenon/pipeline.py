"""Orchestration - the per-slice agent loop (extract -> review -> ground -> repair -> ground)
and per-episode assembly (parse -> segment -> slices -> dedupe)."""
from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

from .grounding import Grounder, check_item, qkey
from .llm import LLM
from .parse import build_doc, parse_transcript
from .prompts import (
    EXTRACT_SCHEMA, EXTRACT_SYSTEM, REPAIR_SYSTEM, REVIEW_SCHEMA, REVIEW_SYSTEM,
    render_extract_user, render_repair_user, render_review_user, validate_extract, validate_review,
)
from .segment import context_for, segment_doc
from .utils import log


# ---------------------------------------------------------------------------------------------
# Item helpers
# ---------------------------------------------------------------------------------------------
def clean_text(s) -> str:
    s = str(s or "")
    s = re.sub(r"\[\d{1,2}:\d{2}(?::\d{2})?\]", " ", s)
    s = re.sub(r"\[[A-Z][A-Z ',.!?-]{2,}\]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def clean_answer(s) -> str:
    s = clean_text(s).strip(" \"'“”‘’")
    return re.sub(r"[.?!,;:]+$", "", s).strip()


def _bool(x) -> bool:
    return x is True or str(x).strip().lower() in ("true", "yes", "1")


def normalize_item(raw: dict) -> dict:
    kind = str(raw.get("kind", "")).lower()
    return {
        "kind": kind if kind in ("starter", "bonus") else "starter",
        "question": clean_text(raw.get("question")),
        "answer": clean_answer(raw.get("answer")),
        "answer_evidence": clean_text(raw.get("answer_evidence")),
        "media_dependent": _bool(raw.get("media_dependent", False)),
        "answer_confirmed": _bool(raw.get("answer_confirmed", True)),
    }


def apply_reviews(cands: list[dict], rev: dict, audit: list, k: int, stage: str) -> list[dict]:
    """Apply keep/fix/drop verdicts. A candidate with no verdict is kept during review and dropped during repair."""
    by_id: dict[int, dict] = {}
    for r in rev.get("reviews", []):
        try:
            by_id[int(r.get("id"))] = r
        except (TypeError, ValueError):
            continue
    out = []
    for i, c in enumerate(cands):
        r = by_id.get(i, {})
        verdict = r.get("verdict", "keep" if stage == "review" else "drop")
        if verdict == "fix":
            c = {**c, "question": clean_text(r.get("question")) or c["question"],
                 "answer": clean_answer(r.get("answer")) or c["answer"]}
        audit.append({"segment": k, "stage": stage, "verdict": verdict, "reason": r.get("reason", ""), "item": c})
        if verdict != "drop":
            out.append(c)
    for m in rev.get("missed", []):
        if not isinstance(m, dict):
            continue
        it = normalize_item({**m, "media_dependent": False, "answer_confirmed": True})
        audit.append({"segment": k, "stage": f"{stage}-missed", "item": it})
        if it["question"] and it["answer"]:
            out.append(it)
    return out


# ---------------------------------------------------------------------------------------------
# Per-slice agent loop
# ---------------------------------------------------------------------------------------------
def process_segment(llm: LLM, k: int, n: int, prev: str, seg: str, nxt: str, verify: bool):
    audit: list[dict] = []
    g = Grounder(prev + "\n" + seg + "\n" + nxt)

    # 1) extract
    obj = llm.complete_json(EXTRACT_SYSTEM, render_extract_user(k, n, prev, seg, nxt), EXTRACT_SCHEMA, validate_extract)
    cands = []
    for raw in obj["items"]:
        it = normalize_item(raw if isinstance(raw, dict) else {})
        why = None
        if not it["question"] or not it["answer"]:
            why = "empty"
        elif it["media_dependent"]:
            why = "media_dependent"
        elif not it["answer_confirmed"]:
            why = "answer_not_confirmed"
        audit.append({"segment": k, "stage": "extract", "dropped": why, "item": it})
        if why is None:
            cands.append(it)

    # 2) review (keep / fix / drop + missed)
    if verify:
        rev = llm.complete_json(REVIEW_SYSTEM, render_review_user(prev, seg, nxt, cands), REVIEW_SCHEMA, validate_review)
        cands = apply_reviews(cands, rev, audit, k, "review")

    # 3) rule-based grounding check
    passed, failed = [], []
    for it in cands:
        why = check_item(it, g)
        if why is None:
            passed.append(it)
        else:
            failed.append((it, why))
            audit.append({"segment": k, "stage": "ground", "failed": why, "item": it})

    # 4) one repair attempt, then the same check again
    if failed:
        rep = llm.complete_json(REPAIR_SYSTEM, render_repair_user(prev, seg, nxt, failed), REVIEW_SCHEMA, validate_review)
        rep["missed"] = []
        for it in apply_reviews([c for c, _ in failed], rep, audit, k, "repair"):
            why = check_item(it, g)
            audit.append({"segment": k, "stage": "ground-after-repair", "failed": why, "item": it})
            if why is None:
                passed.append(it)
    return passed, audit


# ---------------------------------------------------------------------------------------------
# Episode assembly
# ---------------------------------------------------------------------------------------------
def dedupe_items(items: list[dict]) -> list[dict]:
    """Merge near-duplicates (overlapping windows, truncated vs full starter); keep the fuller question."""
    kept: list[dict] = []
    for it in items:
        qk = qkey(it["question"])
        for j, other in enumerate(kept):
            ok = qkey(other["question"])
            short = min(len(qk), len(ok))
            prefix = short >= 40 and (qk.startswith(ok[:short]) or ok.startswith(qk[:short]))
            if qk == ok or prefix or difflib.SequenceMatcher(None, qk, ok, autojunk=False).ratio() >= 0.85:
                if len(qk) > len(ok):
                    kept[j] = it
                break
        else:
            kept.append(it)
    return kept


def build_pairs(raw: str, llm: LLM, verify: bool, label: str, audit_path: Path) -> list[dict]:
    cues = parse_transcript(raw)
    if len(cues) < 10:
        raise RuntimeError("transcript is empty or could not be parsed")
    doc = build_doc(cues)
    spans, mode = segment_doc(doc, cues)
    log(f"[{label}] {len(cues)} cues -> {len(spans)} slices ({mode})")

    items: list[dict] = []
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("w", encoding="utf-8") as af:
        for k, (a, b) in enumerate(spans, 1):
            prev, seg, nxt = context_for(doc, a, b)
            got, audit = process_segment(llm, k, len(spans), prev, seg, nxt, verify)
            items.extend(got)
            for rec in audit:
                af.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log(f"[{label}] slice {k}/{len(spans)}: {len(got)} pairs")
    return dedupe_items(items)
