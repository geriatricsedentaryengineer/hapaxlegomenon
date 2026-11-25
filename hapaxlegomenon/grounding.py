"""Stage 6 (rule-based side) - grounding and sanity checks.

Every question and answer must be made of words that occur in the transcript slice: exact match, or a
close fuzzy match for words of 4+ letters. This catches hallucinated facts, "corrected" wording and
answers invented from the model's own knowledge. Questions that point at a picture or audio clip are dropped.
"""
from __future__ import annotations

import difflib
import re
import unicodedata

STOP = set(
    "a an the of in on at to for by with and or is was were be been are as that this which what who whom whose "
    "where when how why it its from into than then also his her their he she they them there these those one "
    "s i you your my our we".split()
)
Q_MIN_COVERAGE = 0.85
A_MIN_COVERAGE = 0.75
MEDIA_STRONG_RE = re.compile(
    r"\byou(?:'re|\s+are|\s+will)?\s+(?:going\s+to\s+)?(?:see|hear)\b"
    r"|\b(?:this|these)\s+(?:painting|paintings|picture|pictures|image|images|photo|photograph|photographs|map|maps|"
    r"chart|charts|diagram|logo|excerpt|recording|clip)\b"
    r"|\b(?:picture|music|audio|video)\s+(?:starter|bonus|bonuses|round)\b",
    re.I,
)
MEDIA_WEAK_RE = re.compile(
    r"\b(?:this|these)\s+(?:element|compound|piece|pieces|opera|ballet|symphony|song|work|works|flag|building|"
    r"artist|composer|person|structure|shape|species|animal|plant|object)\b",
    re.I,
)


def toks(s: str) -> list[str]:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    s = s.replace("'", "").replace("’", "").replace("‘", "")
    return re.findall(r"[a-z0-9]+", s)


def qkey(q: str) -> str:
    return " ".join(toks(q))


class Grounder:
    def __init__(self, text: str):
        self.vocab = sorted(set(toks(text)))
        self.vset = set(self.vocab)
        self._memo: dict[str, bool] = {}

    def has(self, tok: str) -> bool:
        if tok in self.vset:
            return True
        if tok not in self._memo:
            self._memo[tok] = len(tok) >= 4 and bool(difflib.get_close_matches(tok, self.vocab, n=1, cutoff=0.84))
        return self._memo[tok]

    def coverage(self, s: str) -> float:
        ts = toks(s)
        content = [t for t in ts if t not in STOP] or ts
        return sum(self.has(t) for t in content) / len(content) if content else 0.0


def is_media(q: str) -> bool:
    if MEDIA_STRONG_RE.search(q):
        return True
    return bool(MEDIA_WEAK_RE.search(q)) and len([t for t in toks(q) if t not in STOP]) < 12


def check_item(it: dict, g: Grounder) -> str | None:
    q, a = it["question"], it["answer"]
    qt, at = toks(q), toks(a)
    if len(qt) < 5:
        return "question too short"
    if not at:
        return "empty answer"
    if len(at) > 12:
        return "answer too long (should be a short canonical answer)"
    if is_media(q):
        return "question depends on a picture or audio clip"
    if len(at) >= 2 and f" {' '.join(at)} " in f" {' '.join(qt)} ":
        return "question text contains the answer"
    qc = g.coverage(q)
    if qc < Q_MIN_COVERAGE:
        return f"question wording not found in transcript (coverage {qc:.2f})"
    ac = g.coverage(a)
    if ac < A_MIN_COVERAGE:
        return f"answer wording not found in transcript (coverage {ac:.2f})"
    return None
