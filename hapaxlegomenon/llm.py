"""Minimal OpenAI-compatible chat client (mlx_lm.server, LM Studio, Ollama, llama.cpp).

- temperature 0, fixed seed, and an on-disk response cache, so runs are repeatable and resumable
- a fresh connection per request (mlx_lm.server drops idle keep-alive sockets)
- retries with backoff on dropped connections and 5xx errors (e.g. a Metal out-of-memory in one request)
- JSON-schema response_format when the server supports it, prompt-only JSON otherwise
- <think> blocks stripped; invalid JSON re-asked with the error message
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

import requests

from .utils import log


def strip_think(s: str) -> str:
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S)
    if "</think>" in s:
        s = s.rsplit("</think>", 1)[1]
    return s.strip()


def parse_json(text: str) -> dict:
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    i = t.find("{")
    if i < 0:
        raise ValueError("no JSON object found")
    obj, _ = json.JSONDecoder().raw_decode(t[i:])
    if not isinstance(obj, dict):
        raise ValueError("top-level JSON must be an object")
    return obj


class LLM:
    RETRY_DELAYS = [2, 5, 10, 20, 40, 60]

    def __init__(self, base_url: str, model: str | None, api_key: str, think: bool,
                 max_tokens: int, timeout: float, cache_dir: Path, seed: int = 0):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.api_key, self.think = model, api_key, think
        self.max_tokens, self.timeout, self.seed = max_tokens, timeout, seed
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.use_schema = True

    def _payload(self, messages: list[dict], schema: dict | None) -> dict:
        p = {
            "messages": messages,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        if self.model:
            p["model"] = self.model
        if not self.think:
            p["chat_template_kwargs"] = {"enable_thinking": False}
        if schema is not None and self.use_schema:
            p["response_format"] = {"type": "json_schema", "json_schema": {"name": "result", "strict": True, "schema": schema}}
        return p

    def _post(self, payload: dict) -> str:
        key = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        f = self.cache_dir / f"{key}.json"
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))["content"]

        headers = {"Content-Type": "application/json", "Connection": "close"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        delays = self.RETRY_DELAYS
        for attempt in range(len(delays) + 1):
            try:
                r = requests.post(self.url, json=payload, headers=headers, timeout=self.timeout)
                if r.status_code >= 500:
                    raise requests.ConnectionError(f"server error {r.status_code}: {r.text[:300]}")
                break
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as e:
                if attempt == len(delays):
                    raise RuntimeError(
                        f"LLM server at {self.url} unreachable after {attempt + 1} attempts ({e}). "
                        "Check the server terminal: if it crashed (e.g. out of memory), restart it and rerun; "
                        "finished slices are cached and will not be recomputed."
                    ) from e
                log(f"[llm] connection problem ({type(e).__name__}); retrying in {delays[attempt]}s")
                time.sleep(delays[attempt])
        if r.status_code >= 400:
            raise requests.HTTPError(f"{r.status_code}: {r.text[:500]}", response=r)

        content = r.json()["choices"][0]["message"].get("content") or ""
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps({"content": content}, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, f)
        return content

    def complete_json(self, system: str, user: str, schema: dict, validator, retries: int = 4) -> dict:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        last_err = None
        for _ in range(retries):
            try:
                content = self._post(self._payload(messages, schema))
            except requests.HTTPError as e:
                code = e.response.status_code if e.response is not None else 0
                if self.use_schema and 400 <= code < 500:
                    self.use_schema = False
                    log("[llm] server rejected json_schema response_format; continuing with prompt-only JSON")
                    continue
                raise
            text = strip_think(content)
            try:
                obj = parse_json(text)
                validator(obj)
                return obj
            except ValueError as e:
                last_err = e
                messages = messages[:2] + [
                    {"role": "assistant", "content": text[:6000]},
                    {"role": "user", "content": f"Invalid output ({e}). Reply with ONLY the JSON object in the required format."},
                ]
        raise RuntimeError(f"LLM did not return valid JSON: {last_err}")
