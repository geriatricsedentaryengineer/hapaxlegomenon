"""Stage 3 - rule-based segmentation.

The host opens every starter with fixed wording ("Another starter question", "starter for ten").
The document is split at those phrases, giving about one starter plus its three bonuses per slice.
If fewer than MIN_MARKERS phrases are found, overlapping time windows are used instead, and
the near-duplicates this creates are removed later in pipeline.dedupe_items.
"""
from __future__ import annotations

import bisect
import re

from .parse import Cue

_G = r"(?:\s+|\s*\[\d{1,2}:\d{2}(?::\d{2})?\]\s*)+"  # whitespace, possibly across a cue timestamp
MARKER_RE = re.compile(
    rf"\b(?:here{_G}is|here's){_G}(?:your{_G})?(?:first{_G})?starter\b"
    rf"|\banother{_G}starter\b"
    rf"|\bstarter{_G}for{_G}(?:ten|10)\b"
    rf"|\b(?:next|first){_G}starter{_G}question\b",
    re.I,
)
MIN_MARKERS = 8
MAX_SEG_CHARS = 9000
SEG_OVERLAP_CHARS = 1500
WIN_S, WIN_OVERLAP_S = 180.0, 45.0
CTX_BEFORE, CTX_AFTER = 700, 400


def _split_long(doc: str, a: int, b: int) -> list[tuple[int, int]]:
    if b - a <= MAX_SEG_CHARS:
        return [(a, b)]
    mid = doc.rfind("\n", a, (a + b) // 2)
    if mid <= a:
        mid = (a + b) // 2
    second = doc.rfind("\n", a, max(a + 1, mid - SEG_OVERLAP_CHARS))
    second = second + 1 if second > a else mid
    return _split_long(doc, a, mid) + _split_long(doc, second, b)


def segment_doc(doc: str, cues: list[Cue]) -> tuple[list[tuple[int, int]], str]:
    """-> ([(start_char, end_char), ...], mode)."""
    starts: list[int] = []
    for m in MARKER_RE.finditer(doc):
        if not starts or m.start() - starts[-1] > 80:
            starts.append(m.start())
    if len(starts) >= MIN_MARKERS:
        spans = list(zip(starts, starts[1:] + [len(doc)]))
        mode = "host-markers"
    else:
        offs, pos = [], 0
        for line in doc.split("\n"):
            offs.append(pos)
            pos += len(line) + 1
        times = [c.t for c in cues]
        spans, T = [], times[0]
        while T <= times[-1]:
            i = bisect.bisect_left(times, T)
            j = bisect.bisect_left(times, T + WIN_S)
            if i < len(times):
                spans.append((offs[i], offs[j] if j < len(offs) else len(doc)))
            T += WIN_S - WIN_OVERLAP_S
        mode = "time-windows"
    out: list[tuple[int, int]] = []
    for a, b in spans:
        out.extend(_split_long(doc, a, b))
    return [(a, b) for a, b in out if doc[a:b].strip()], mode


def context_for(doc: str, a: int, b: int) -> tuple[str, str, str]:
    """(preceding context, segment, following context) for the span [a, b)."""
    prev = doc[max(0, a - CTX_BEFORE):a]
    if "\n" in prev and a - CTX_BEFORE > 0:
        prev = prev.split("\n", 1)[1]
    return prev, doc[a:b], doc[b:b + CTX_AFTER]
