"""Stage 2 - subtitle text -> timestamped cues -> one '[mm:ss] text' document.

Accepts WebVTT, SRT, and plain 'mm:ss text' transcripts (YouTube transcript-panel style).
All-caps caption lines (APPLAUSE, THEY CONFER, MUSIC PLAYS) become [TAGS], which tells the LLM
who is speaking and where the music and picture rounds are.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass


@dataclass
class Cue:
    t: float
    text: str


ARROW_RE = re.compile(r"^\s*(\d[\d:.,]*)\s*-->\s*(\d[\d:.,]*)")
PLAIN_TS_RE = re.compile(r"^\s*(\d{1,2}(?::\d{2}){1,2})(?:\s+(.*))?$")
TAG_RE = re.compile(r"<[^>]+>")
AUTO_CAPTION_RE = re.compile(r"<\d{2}:\d{2}:\d{2}\.\d{3}>|<c>")


def ts_to_seconds(s: str) -> float:
    parts = s.strip().replace(",", ".").split(":")
    sec = float(parts[-1])
    mins = int(parts[-2]) if len(parts) >= 2 else 0
    hrs = int(parts[-3]) if len(parts) >= 3 else 0
    return hrs * 3600 + mins * 60 + sec


def _clean_line(line: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(TAG_RE.sub("", line))).strip()


def _mark_event(line: str) -> str:
    letters = [c for c in line if c.isalpha()]
    if len(letters) >= 4 and not any(c.islower() for c in letters):
        return "[" + line.strip("[]() ") + "]"
    return line


def parse_timed(raw: str) -> list[Cue]:
    """WebVTT / SRT."""
    cues: list[Cue] = []
    t: float | None = None
    buf: list[str] = []

    def flush():
        if t is not None and buf:
            text = " ".join(buf).strip()
            if text:
                cues.append(Cue(t, text))

    for line in raw.splitlines():
        m = ARROW_RE.match(line)
        if m:
            flush()
            t, buf = ts_to_seconds(m.group(1)), []
            continue
        if not line.strip():
            flush()
            t, buf = None, []
            continue
        if t is None:
            continue  # header, NOTE/STYLE blocks, SRT index lines
        c = _clean_line(line)
        if c:
            buf.append(_mark_event(c))
    flush()
    return cues


def parse_plain(raw: str) -> list[Cue]:
    """'mm:ss text' lines plus continuation lines."""
    cues: list[Cue] = []
    for line in raw.splitlines():
        m = PLAIN_TS_RE.match(line)
        if m:
            cues.append(Cue(ts_to_seconds(m.group(1)), ""))
            rest = m.group(2) or ""
        else:
            rest = line
        c = _clean_line(rest)
        if not c:
            continue
        if not cues:
            cues.append(Cue(0.0, ""))
        cues[-1].text = (cues[-1].text + " " + _mark_event(c)).strip()
    return [c for c in cues if c.text]


def dedupe_rolling(cues: list[Cue]) -> list[Cue]:
    """Auto-captions repeat the previous line at the start of each cue; drop that overlap."""
    out: list[Cue] = []
    for c in cues:
        if out:
            prev, cur = out[-1].text.split(), c.text.split()
            if prev == cur:
                continue
            k = 0
            for n in range(min(len(prev), len(cur)), 0, -1):
                if prev[-n:] == cur[:n]:
                    k = n
                    break
            if k:
                cur = cur[k:]
                if not cur:
                    continue
                c = Cue(c.t, " ".join(cur))
        out.append(c)
    return out


def parse_transcript(raw: str) -> list[Cue]:
    raw = raw.lstrip("﻿")
    cues = parse_timed(raw) if any(ARROW_RE.match(l) for l in raw.splitlines()) else parse_plain(raw)
    if AUTO_CAPTION_RE.search(raw):
        cues = dedupe_rolling(cues)
    for c in cues:
        c.text = c.text.replace("\n", " ")
    return cues


def fmt_ts(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


def build_doc(cues: list[Cue]) -> str:
    """One cue per line: '[mm:ss] text'."""
    return "\n".join(f"[{fmt_ts(c.t)}] {c.text}" for c in cues)
