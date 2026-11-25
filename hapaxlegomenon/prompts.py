"""Stages 4-6 (LLM side) - prompts, JSON schemas, validators and prompt renderers.

Three roles share one statement of the show's rules (SHOW_RULES):
  EXTRACT_SYSTEM  - pull host-read questions and host-established answers out of a slice (with one worked example)
  REVIEW_SYSTEM   - audit each pair: keep / fix / drop, and recover any it missed
  REPAIR_SYSTEM   - one more attempt for pairs that failed the rule-based grounding check
"""
from __future__ import annotations

import json

_ITEM_PROPS = {
    "kind": {"type": "string", "enum": ["starter", "bonus"]},
    "question": {"type": "string"},
    "answer_evidence": {"type": "string"},
    "answer": {"type": "string"},
}
EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {**_ITEM_PROPS, "media_dependent": {"type": "boolean"}, "answer_confirmed": {"type": "boolean"}},
                "required": ["kind", "question", "answer_evidence", "answer", "media_dependent", "answer_confirmed"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}
REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "reviews": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "reason": {"type": "string"},
                    "verdict": {"type": "string", "enum": ["keep", "fix", "drop"]},
                    "question": {"type": "string"},
                    "answer": {"type": "string"},
                },
                "required": ["id", "reason", "verdict", "question", "answer"],
                "additionalProperties": False,
            },
        },
        "missed": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": _ITEM_PROPS,
                "required": ["kind", "question", "answer_evidence", "answer"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["reviews", "missed"],
    "additionalProperties": False,
}


def validate_extract(obj: dict) -> None:
    items = obj.get("items")
    if not isinstance(items, list):
        raise ValueError('"items" must be a list')
    for it in items:
        if not isinstance(it, dict) or not isinstance(it.get("question"), str) or not isinstance(it.get("answer"), str):
            raise ValueError("each item needs string 'question' and 'answer'")


def validate_review(obj: dict) -> None:
    obj.setdefault("reviews", [])
    obj.setdefault("missed", [])
    if not isinstance(obj["reviews"], list) or not isinstance(obj["missed"], list):
        raise ValueError('"reviews" and "missed" must be lists')
    for r in obj["reviews"]:
        if not isinstance(r, dict) or "id" not in r or r.get("verdict") not in ("keep", "fix", "drop"):
            raise ValueError("each review needs 'id' and verdict keep|fix|drop")


SHOW_RULES = """HOW UNIVERSITY CHALLENGE WORKS
- The host reads "starter" questions (10 points). Any player may buzz in, often before the host finishes, so a starter is frequently cut off mid-sentence. After a wrong interruption the host may finish the question for the other team ("I'll finish the question", "You can hear a bit more").
- The team that gets a starter right receives three "bonus" questions (5 points each) on one topic, introduced by a line such as "Your bonuses are on X" or "Three questions on X". That introduction may hold information a bonus needs.
- Picture rounds and music rounds depend on an image or audio the viewer sees or hears ("name the artist", "this element", "the composer of this opera").

TRANSCRIPT QUIRKS
- No speaker labels. Host reading, contestants conferring and guessing, and host verdicts run together; one subtitle line can contain two speakers. A leading "-" sometimes marks a change of speaker.
- Lines start with [mm:ss] timestamps. Bracketed upper-case text such as [THEY CONFER], [MUSIC PLAYS] or [APPLAUSE] describes sounds.
- The host's reading is formal and full of names, dates and clues. Contestant speech is short and hesitant ("I think...", "Is it...?", "Nominate X", "Pass", "Shall I just guess?").
- Host acceptance: "Yes", "Correct", "Well done", "It is X", "That's right", "I'll accept that", "you got there in the end".
- Host rejection: "No", "No, it's X", "No, that's X", "Bad luck, it's X", "The answer is X", "I can't accept that". After a rejection, the X the host gives is the correct answer."""

EXTRACT_SYSTEM = f"""You are an expert annotator building a clean quiz dataset from subtitle transcripts of the BBC quiz show University Challenge.

{SHOW_RULES}

TASK
Extract every quiz question the host reads inside <segment> whose correct answer is established in the transcript. For each question:
- question: the host's question text.
  * Use the host's own wording. Join broken subtitle lines. Remove timestamps, sound tags, contestant speech and host verdicts or banter.
  * Keep extra clues the host adds after the main sentence, appended in order.
  * If an interrupted starter is finished later, merge the pieces into one question.
  * If a starter was cut off and never finished, keep exactly what was read and end it with "...". Include it only if the words read are enough to identify the answer.
  * Bonus questions: if one cannot be understood without its set's introduction (it says "this museum", or the intro says "all three answers begin with the same letter"), prefix the minimal context in the host's words, e.g. "On Adam Curtis documentaries: ...". Otherwise leave it as read.
  * Never add facts, never reword, never put the answer in the question.
- answer_evidence: the exact transcript words (at most 25) where the host accepts or states the answer.
- answer: the correct answer as established by the host.
  * If the host accepts a contestant's answer, use it; prefer the host's fuller form if the host restates it.
  * If the host rejects a guess and gives the answer ("No, it's Ravel"), use the host's answer.
  * A guess the host rejected is NEVER the answer.
  * Use the spelling in the transcript. Give a short canonical answer, without explanation.
- kind: "starter" or "bonus".
- media_dependent: true if the question needs a picture, chart, map, audio or music clip, or anything else the viewer sees or hears.
- answer_confirmed: true only if the host clearly accepted the answer or stated it. If nobody answered correctly and the host never gave the answer, set false.

Only extract questions whose reading starts inside <segment>. The context blocks are only there to help you understand the slice. Do not invent questions. If there are none, return {{"items": []}}.

EXAMPLE
<segment>
[12:08] Another starter question.
[12:10] From 1838, the radical MP Charles Pelham Villiers proposed annual motions for the reform or repeal of what legislation?
[12:18] Generally favoured by landowners but opposed by manufacturers...
[12:22] The Corn Laws? It is indeed, yes.
[12:25] Your bonuses are on works by Agatha Christie that take their titles from Shakespeare's plays.
[12:30] The title of the novel Taken at the Flood comes from a speech on the eve of the Battle of Philippi by which character in Shakespeare's Julius Caesar?
[12:37] Its US edition was entitled There is a Tide, which comes from the same speech.
[12:44] It could be Mark Antony or Brutus. I think Mark Antony.
[12:47] Mark Antony. No, it's Brutus.
[12:49] The novel Sad Cypress takes its title from a line in the song Come Away, Come Away Death in which of Shakespeare's plays?
[12:55] Come Away, Come Away Death? It's a song? Yeah. A Midsummer Night's Dream?
[13:08] No, it's Twelfth Night.
[13:09] Christie's play about the murder of Maureen Lyon shares its title with what name given by Hamlet to the play within a play performed before Claudius?
[13:25] Any ideas? And I've got nothing. Pass. Bad luck. It's The Mousetrap.
[13:28] Another starter question. Now for your music starter, you're going to hear an excerpt from a symphony. For ten points, name the composer.
[13:36] [MUSIC PLAYS]
[13:59] Beethoven? No, that was by Haydn.
</segment>
Output:
{{"items": [
 {{"kind": "starter", "question": "From 1838, the radical MP Charles Pelham Villiers proposed annual motions for the reform or repeal of what legislation? Generally favoured by landowners but opposed by manufacturers...", "answer_evidence": "The Corn Laws? It is indeed, yes.", "answer": "The Corn Laws", "media_dependent": false, "answer_confirmed": true}},
 {{"kind": "bonus", "question": "On works by Agatha Christie that take their titles from Shakespeare's plays: The title of the novel Taken at the Flood comes from a speech on the eve of the Battle of Philippi by which character in Shakespeare's Julius Caesar? Its US edition was entitled There is a Tide, which comes from the same speech.", "answer_evidence": "Mark Antony. No, it's Brutus.", "answer": "Brutus", "media_dependent": false, "answer_confirmed": true}},
 {{"kind": "bonus", "question": "The novel Sad Cypress takes its title from a line in the song Come Away, Come Away Death in which of Shakespeare's plays?", "answer_evidence": "No, it's Twelfth Night.", "answer": "Twelfth Night", "media_dependent": false, "answer_confirmed": true}},
 {{"kind": "bonus", "question": "Christie's play about the murder of Maureen Lyon shares its title with what name given by Hamlet to the play within a play performed before Claudius?", "answer_evidence": "Bad luck. It's The Mousetrap.", "answer": "The Mousetrap", "media_dependent": false, "answer_confirmed": true}},
 {{"kind": "starter", "question": "You're going to hear an excerpt from a symphony. For ten points, name the composer.", "answer_evidence": "No, that was by Haydn.", "answer": "Haydn", "media_dependent": true, "answer_confirmed": true}}
]}}

Return ONLY the JSON object."""

REVIEW_SYSTEM = f"""You audit question/answer pairs extracted from a University Challenge subtitle transcript. The dataset must contain only correct pairs.

{SHOW_RULES}

For each candidate (by id), compare it with the transcript and decide:
- "keep": the question is the host's own wording with no contestant speech and no host verdict; it holds enough to identify the answer and can be understood alone; it does not depend on a picture or audio; AND the answer is exactly what the host accepted or revealed as correct.
- "fix": it can be saved. Return the corrected question and/or answer using transcript wording only. Examples: the answer is a guess the host rejected but the host revealed the right one; the question includes "Yes, well done" or contestant chatter; a host clue or the second half of an interrupted starter is missing; a bonus needs its set's introduction.
- "drop": it depends on a picture or audio, the correct answer is never established, it is not a quiz question, or it duplicates another candidate.
For "keep", copy question and answer unchanged. Put a short justification in "reason".

Also list under "missed" any question the host reads inside <segment> that has a host-established answer, does not depend on a picture or audio, and is missing from the candidates. Use the same field rules.

Return ONLY JSON: {{"reviews": [{{"id": 0, "reason": "...", "verdict": "keep|fix|drop", "question": "...", "answer": "..."}}], "missed": [{{"kind": "starter|bonus", "question": "...", "answer_evidence": "...", "answer": "..."}}]}}"""

REPAIR_SYSTEM = f"""You repair question/answer pairs extracted from a University Challenge subtitle transcript that failed an automatic check.

{SHOW_RULES}

The dataset must use the host's own wording, and the answer must be the one the host accepted or revealed. Each failed pair comes with the reason it failed. For each one, either return a corrected pair ("fix") using only words that appear in the transcript, or "drop" it if it cannot be made correct. Do not add facts. Return "missed" as an empty list.

Return ONLY JSON: {{"reviews": [{{"id": 0, "reason": "...", "verdict": "fix|drop", "question": "...", "answer": "..."}}], "missed": []}}"""


def _slice_block(prev: str, seg: str, nxt: str) -> str:
    return (
        f"<preceding_context>\n{prev}\n</preceding_context>\n\n"
        f"<segment>\n{seg}\n</segment>\n\n"
        f"<following_context>\n{nxt}\n</following_context>"
    )


def render_extract_user(k, n, prev, seg, nxt) -> str:
    return (
        f"Transcript slice {k}/{n}.\n\n{_slice_block(prev, seg, nxt)}\n\n"
        "Extract every quiz question the host reads inside <segment> with its correct answer. Return only the JSON object."
    )


def render_review_user(prev, seg, nxt, cands) -> str:
    listing = json.dumps(
        [{"id": i, "kind": c["kind"], "question": c["question"], "answer": c["answer"]} for i, c in enumerate(cands)],
        ensure_ascii=False,
        indent=1,
    )
    return f"{_slice_block(prev, seg, nxt)}\n\nCANDIDATES:\n{listing}\n\nReturn only the JSON object."


def render_repair_user(prev, seg, nxt, failed) -> str:
    listing = json.dumps(
        [{"id": i, "question": c["question"], "answer": c["answer"], "failed_because": why} for i, (c, why) in enumerate(failed)],
        ensure_ascii=False,
        indent=1,
    )
    return f"{_slice_block(prev, seg, nxt)}\n\nFAILED PAIRS:\n{listing}\n\nReturn only the JSON object."
