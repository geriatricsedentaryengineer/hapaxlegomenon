"""Stage 1 - inputs and subtitle download.

youtube-transcript-api is the primary fetcher (light, no JS runtime). yt-dlp is the fallback,
e.g. when YouTube blocks the transcript API, and is also used to expand playlist/channel URLs.
Subtitles are cached as .vtt in <workdir>/subs, so each video is downloaded only once.
"""
from __future__ import annotations

import re
from pathlib import Path

from .utils import log

YT_ID_RE = re.compile(r"(?:[?&]v=|youtu\.be/|/shorts/|/live/|/embed/)([A-Za-z0-9_-]{11})")
CHANNEL_RE = re.compile(r"^https?://(?:www\.|m\.)?youtube\.com/(?:@[^/?#]+|channel/[^/?#]+|c/[^/?#]+|user/[^/?#]+)/?$")
SUB_EXTS = (".vtt", ".srt")
LANG_PREF = ["en-GB", "en", "en-US", "en-orig"]


def _ydl_opts(cookies_from_browser: str | None, **extra) -> dict:
    opts = {"quiet": True, "no_warnings": True, "noprogress": True}
    if cookies_from_browser:
        opts["cookiesfrombrowser"] = (cookies_from_browser,)
    opts.update(extra)
    return opts


def list_videos(url: str, title_filter: str, cookies: str | None, limit: int | None) -> list[str]:
    """Expand a playlist or channel URL into watch URLs whose titles match title_filter."""
    import yt_dlp

    if CHANNEL_RE.match(url):
        url = url.rstrip("/") + "/videos"
    with yt_dlp.YoutubeDL(_ydl_opts(cookies, extract_flat="in_playlist", skip_download=True)) as ydl:
        info = ydl.extract_info(url, download=False)
    pat = re.compile(title_filter, re.I) if title_filter else None
    urls: list[str] = []

    def walk(entries):
        for e in entries or []:
            if not e:
                continue
            if e.get("entries"):
                walk(e["entries"])
                continue
            vid = e.get("id") or ""
            if len(vid) != 11:
                continue
            if pat and not pat.search(e.get("title") or ""):
                continue
            urls.append(f"https://www.youtube.com/watch?v={vid}")

    walk(info.get("entries"))
    urls = list(dict.fromkeys(urls))
    return urls[:limit] if limit else urls


def expand_inputs(inputs: list[str], title_filter: str, cookies: str | None, limit: int | None) -> list[tuple[str, str]]:
    """-> [("file", path) | ("url", watch_url)], order-preserving and unique."""
    out: list[tuple[str, str]] = []
    for item in inputs:
        if Path(item).is_file():
            out.append(("file", item))
        elif YT_ID_RE.search(item):
            out.append(("url", item))
        else:
            found = list_videos(item, title_filter, cookies, limit)
            log(f"[list] {item} -> {len(found)} matching videos")
            out.extend(("url", u) for u in found)
    return list(dict.fromkeys(out))


def _pick_sub_file(sub_dir: Path, vid: str) -> Path | None:
    cands = [p for p in sorted(sub_dir.glob(f"{vid}.*")) if p.suffix in SUB_EXTS]
    if not cands:
        return None

    def rank(p: Path):
        lang = p.name[len(vid) + 1:].rsplit(".", 1)[0]
        if lang in LANG_PREF:
            return (LANG_PREF.index(lang), p.name)
        return (len(LANG_PREF) + (0 if lang.lower().startswith("en") else 1), p.name)

    return sorted(cands, key=rank)[0]


def _vtt_ts(t: float) -> str:
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms % 3600000 // 60000:02d}:{ms % 60000 // 1000:02d}.{ms % 1000:03d}"


def fetch_with_transcript_api(vid: str, sub_dir: Path, allow_auto: bool) -> Path:
    """Primary fetcher. Prefers uploader (manual) English subtitles; saves them as .vtt."""
    from youtube_transcript_api import YouTubeTranscriptApi

    if hasattr(YouTubeTranscriptApi, "list_transcripts"):  # 0.6.x
        tlist = YouTubeTranscriptApi.list_transcripts(vid)
    else:  # 1.x
        tlist = YouTubeTranscriptApi().list(vid)
    trs = [t for t in tlist if t.language_code.lower().startswith("en")]

    def rank(t):
        lc = t.language_code
        return (LANG_PREF.index(lc) if lc in LANG_PREF else len(LANG_PREF), lc)

    manual = sorted((t for t in trs if not t.is_generated), key=rank)
    auto = sorted((t for t in trs if t.is_generated), key=rank)
    if manual:
        tr = manual[0]
    elif allow_auto and auto:
        tr = auto[0]
        log(f"[{vid}] WARNING: no uploader subtitles, using YouTube auto-captions (less accurate)")
    else:
        raise RuntimeError("no uploader English subtitles via transcript API")

    lines = ["WEBVTT", ""]
    for s in tr.fetch():
        text = s.text if hasattr(s, "text") else s["text"]
        start = float(s.start if hasattr(s, "start") else s["start"])
        dur = float(s.duration if hasattr(s, "duration") else s.get("duration", 2.0))
        text = "\n".join(l for l in str(text).splitlines() if l.strip())
        if text:
            lines += [f"{_vtt_ts(start)} --> {_vtt_ts(start + dur)}", text, ""]
    if len(lines) <= 2:
        raise RuntimeError("transcript API returned an empty transcript")
    out = sub_dir / f"{vid}.{tr.language_code}.vtt"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def fetch_with_ytdlp(url: str, sub_dir: Path, allow_auto: bool, cookies: str | None) -> tuple[str, str]:
    """Fallback fetcher. Downloads subtitles only (never the video)."""
    import yt_dlp

    m = YT_ID_RE.search(url)
    vid = m.group(1) if m else None
    passes = [(False, ["en.*"])] + ([(True, ["en", "en-orig"])] if allow_auto else [])
    for auto, langs in passes:
        opts = _ydl_opts(
            cookies,
            skip_download=True,
            writesubtitles=True,
            writeautomaticsub=auto,
            subtitleslangs=langs,
            subtitlesformat="vtt/srt/best",
            outtmpl=str(sub_dir / "%(id)s.%(ext)s"),
            noplaylist=True,
        )
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
        vid = info.get("id") or vid
        f = _pick_sub_file(sub_dir, vid) if vid else None
        if f:
            if auto:
                log(f"[{vid}] WARNING: no uploader subtitles, using YouTube auto-captions (less accurate)")
            return vid, f.read_text(encoding="utf-8", errors="replace")
    raise RuntimeError("no English subtitles found (use --allow-auto-subs to fall back to auto-captions)")


def fetch_subtitles(url: str, sub_dir: Path, allow_auto: bool, cookies: str | None) -> tuple[str, str]:
    """Return (video_id, raw subtitle text): cache -> youtube-transcript-api -> yt-dlp."""
    sub_dir.mkdir(parents=True, exist_ok=True)
    m = YT_ID_RE.search(url)
    if m:
        vid = m.group(1)
        cached = _pick_sub_file(sub_dir, vid)
        if cached:
            return vid, cached.read_text(encoding="utf-8", errors="replace")
        try:
            f = fetch_with_transcript_api(vid, sub_dir, allow_auto)
            return vid, f.read_text(encoding="utf-8")
        except Exception as e:
            log(f"[{vid}] transcript API failed ({type(e).__name__}: {str(e)[:200]}); falling back to yt-dlp")
    return fetch_with_ytdlp(url, sub_dir, allow_auto, cookies)
