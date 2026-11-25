# HapaxLegomenon

Turns **University Challenge** episodes from YouTube (e.g. [`@CosmicPumpkin`](https://www.youtube.com/@CosmicPumpkin) who uploads with English subtitles) into a clean dataset:

```
question,answer
"The nicknames 'Cheesemongers,' 'Cherry Pickers,' 'Bob's Own,' 'The Emperor's Chambermaids,' and 'The Immortals' have been used to describe which groups of men?",Homosexuals
```

The CSV has exactly two columns. It contains only pairs whose answer the host accepted or revealed on air. Picture-round and music-round items, and questions nobody got right and the host never answered, are left out.

Tested locally on Apple Silicon (24GB) with **Qwen3.8-27B (4-bit MLX)**. Sample: [S56E18](https://www.youtube.com/watch?v=PRAJjUenlIE) in [uc.csv](https://github.com/geriatricsedentaryengineer/hapaxlegomenon/blob/main/sample/uc.csv)

---

## 1. Setup (commands used)

```bash
# Homebrew Python 3.12. macOS's built-in Python 3.9 gets an outdated yt-dlp that YouTube rejects
# ("The page needs to be reloaded").
brew install python@3.12 deno uv          # deno: JS runtime the yt-dlp fallback needs for YouTube

cd HapaxLegomenon
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt           # or: pip install -e .   (adds the `hapax` command)

# Model server, installed as an isolated tool
uv tool install mlx-lm
```

## 2. Start the local model (separate terminal)

```bash
# Let the GPU use more of the unified memory (24 GB Mac: 20000 MB). Resets at reboot.
sudo sysctl iogpu.wired_limit_mb=20000

# Keep only one saved prompt in the server's prompt cache. Without this limit, saved prompts
# pile up and a 24 GB Mac hits a Metal "Insufficient Memory" error after a few slices.
mlx_lm.server --model dwsllc/Qwen3.8-27B-4bit --port 8080 --prompt-cache-size 1
```

| Mac memory | Model | Notes |
|---|---|---|
| 24 GB | `Qwen3.8-27B` 4-bit MLX (~16 GB) | tested setup; quit browsers and other heavy apps |
| 36–64 GB | `Qwen3.8-27B` 8-bit MLX (~30 GB) | best accuracy |
| any, for speed | `Qwen3.6-35B-A3B` 4-bit MLX (~20 GB) | MoE with ~3B active parameters: much faster, a little less careful |

LM Studio (`--base-url http://127.0.0.1:1234/v1`) and Ollama (`--base-url http://127.0.0.1:11434/v1 --model <name>`) also work, since any OpenAI-compatible server does.

## 3. Run

```bash
# one episode
python hapax.py "https://www.youtube.com/watch?v=PRAJjUenlIE" -o uc.csv

# whole channel (only titles matching "University Challenge"), adding to an existing CSV
python hapax.py "https://www.youtube.com/@CosmicPumpkin" -o uc.csv --append

# first 10 videos of a playlist
python hapax.py "https://www.youtube.com/playlist?list=..." -o uc.csv --append --limit 10

# a transcript file you already have (.vtt, .srt, or "mm:ss text" lines)
python hapax.py episode.txt -o uc.csv

# same thing as a module, or via the installed command
python -m hapaxlegomenon <url> -o uc.csv
hapax <url> -o uc.csv
```

| Flag | Purpose |
|---|---|
| `-o / --output` | CSV path (default `uc_dataset.csv`) |
| `--append` | merge into an existing CSV, skipping questions already in it |
| `--base-url`, `--model`, `--api-key` | LLM server settings (env: `HAPAX_LLM_BASE_URL`, `HAPAX_LLM_MODEL`, `HAPAX_LLM_API_KEY`) |
| `--no-verify` | skip the review pass: about 2× faster, less accurate |
| `--think` | let hybrid-reasoning models think before answering (slower) |
| `--allow-auto-subs` | use YouTube auto-captions if a video has no uploaded subtitles |
| `--cookies-from-browser chrome` | only if YouTube asks you to sign in (yt-dlp fallback) |
| `--title-filter`, `--limit` | filter and limit when expanding playlists and channels |
| `--workdir` | caches and audit logs (default `hapax_work/`) |

---

## 4. Architecture

### Why rules plus an LLM

The subtitles are accurate but have **no speaker labels**. One line often holds a contestant's guess and the host's ruling together: `Mark Antony. No, it's Brutus.` or `Iago? Othello. … It's Otello`. Pure rules would put rejected guesses into the dataset. So rules do everything that can be done reliably without an LLM, and the LLM is used only for the step that needs understanding: which words the host read and which answer the host accepted. Rules then check the LLM's output too.

### Pipeline

```
 YouTube URL / playlist / channel / local file
        │
        ▼
 ┌──────────────┐  cache → youtube-transcript-api (uploader subtitles) → yt-dlp fallback
 │ 1  fetch     │  subtitles only, never the video; saved as <workdir>/subs/<id>.<lang>.vtt
 └──────┬───────┘
        ▼
 ┌──────────────┐  VTT / SRT / "mm:ss text" → cues; APPLAUSE, THEY CONFER, MUSIC PLAYS → [TAGS]
 │ 2  parse     │  → one document, one "[mm:ss] text" line per cue
 └──────┬───────┘
        ▼
 ┌──────────────┐  split at the host's fixed phrases ("Another starter question", "starter for ten")
 │ 3  segment   │  ≈ 1 starter + its 3 bonuses per slice; overlapping 3-min windows as a fallback
 └──────┬───────┘
        ▼   for each slice (with ~700 chars of context before and ~400 after)
 ┌────────────────────────────────────────────────────────────────────────┐
 │ 4  EXTRACT  (LLM)   host-read question + host-established answer,        │
 │                     media_dependent / answer_confirmed flags, evidence   │
 │        ▼  drop media-dependent and unconfirmed items                     │
 │ 5  REVIEW   (LLM)   keep / fix / drop each pair, add any it missed       │
 │        ▼                                                                │
 │ 6  GROUND   (rules) question and answer words must occur in the slice;   │
 │                     picture/audio wording, overlong answers, answer      │
 │                     inside the question → fail                           │
 │        ▼  failures only                                                  │
 │    REPAIR   (LLM)   fix with transcript wording, or drop → GROUND again  │
 └──────┬─────────────────────────────────────────────────────────────────┘
        ▼
 ┌──────────────┐  merge near-duplicates (keep the fuller question), skip questions already in the CSV,
 │ 7  write     │  atomic write of question,answer after every episode
 └──────────────┘
```

### Modules

```
HapaxLegomenon/
├── hapax.py                  launcher: python hapax.py …
├── pyproject.toml            pip install -e .  →  `hapax` command
├── requirements.txt
└── hapaxlegomenon/
    ├── cli.py                argument parsing, loop over videos, CSV merge/dedupe
    ├── fetch.py              stage 1: URL expansion (yt-dlp), transcript API, yt-dlp fallback, subtitle cache
    ├── parse.py              stage 2: VTT/SRT/plain parsers, sound tags, auto-caption de-rolling, document builder
    ├── segment.py            stage 3: starter-phrase regex, time-window fallback, long-slice splitting, context
    ├── llm.py                OpenAI-compatible client: temp 0, seed, disk cache, retries, JSON schema, <think> strip
    ├── prompts.py            show rules, extract/review/repair prompts (worked example), JSON schemas, validators
    ├── grounding.py          stage 6: tokeniser, fuzzy vocabulary coverage, media detector, check_item
    ├── pipeline.py           per-slice agent loop (extract → review → ground → repair) and episode assembly
    ├── io_csv.py             stage 7: two-column CSV load and atomic write
    └── utils.py              logging, safe file names
```

### Design decisions

- **Correct over complete.** Items are dropped whenever correctness is in doubt: media-dependent, no answer from the host, wording not found in the transcript, or still failing after one repair.
- **The host's answer wins.** A guess the host rejected is never the answer. When the host says "No, it's X", X is the answer.
- **Self-contained questions.** Extra clues the host adds are appended. An interrupted starter keeps the words read so far and ends with `...` (only if that much identifies the answer). A bonus that needs its set's introduction gets a minimal prefix such as `On Adam Curtis documentaries: …`.
- **Repeatable and resumable.** Temperature 0 and a fixed seed, and every LLM response is cached by a hash of the request. A rerun gives the same CSV, and a crashed run carries on from the last finished slice.
- **Robust to a fragile local server.** One connection per request, and backoff retries (2 s → 60 s) for dropped connections and 5xx errors such as a Metal out-of-memory in a single request.
- **Auditable.** `<workdir>/audit/<video>.jsonl` records every candidate with its stage, verdict and reason (extracted, reviewed, failed grounding, repaired).

### Working directory

```
hapax_work/
├── subs/          downloaded subtitles (<id>.<lang>.vtt)
├── llm_cache/     one JSON file per LLM request (safe to delete; forces recomputation)
└── audit/         <video>.jsonl decision logs
```

---

## 5. Troubleshooting (problems hit during development)

| Symptom | Cause | Fix |
|---|---|---|
| `ERROR: [youtube] …: The page needs to be reloaded` | outdated yt-dlp installed on macOS Python 3.9 | Homebrew Python 3.12 venv and `pip install -U "yt-dlp[default]"`. The transcript API is now tried first in any case. |
| `NotOpenSSLWarning … LibreSSL 2.8.3` | system Python 3.9 | same: use Homebrew Python |
| `ConnectionError: Remote end closed connection without response` | `mlx_lm.server` dropped the connection or crashed | the client now retries automatically; check the server terminal |
| `[METAL] … Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)` | model + saved prompt caches + working memory exceed the GPU limit | `sudo sysctl iogpu.wired_limit_mb=20000`, `--prompt-cache-size 1`, close heavy apps, or use a smaller or MoE model |
| `Sign in to confirm you're not a bot` | YouTube bot check on the yt-dlp fallback | `--cookies-from-browser chrome` |
| transcript API `RequestBlocked` / `IpBlocked` | YouTube blocking your IP for the transcript API | handled: falls back to yt-dlp automatically |

If the old single-file script left caches in `uc_work/`, pass `--workdir uc_work` to reuse its cached subtitles and LLM responses. The prompts are unchanged, so the cache still matches.


## To add additional thingy (later...)
- [ ] Include left out questions: picture-round and music-round items, and questions nobody got right and the host never answered.
- [ ] Try speech diarization, yt-dlp for audio extraction
- [ ] Features to add (tentative): team_name, which_team_answered, which_team_participant_answered, points_scored_after_each_answer/penalty, answered_by_which_team_member, and others...

## License

MIT
