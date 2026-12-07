"""Minimal OpenAI-compatible chat client with an append-only response cache.

Configuration comes from the environment so no key is ever written to configs or logs:
DIAGFID_LLM_BASE_URL (default https://api.openai.com/v1), DIAGFID_LLM_API_KEY (falls back to
OPENAI_API_KEY) and DIAGFID_LLM_MODEL. Cached responses make evolution reruns reproducible and
let a run be audited call by call.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from pathlib import Path

from diagfid.utils.io import stable_hash


class LLMClient:
    def __init__(self, model: str | None = None, base_url: str | None = None,
                 temperature: float = 0.7, cache_path: str | Path | None = None,
                 timeout: float = 180.0, max_tokens: int = 4000):
        self.base_url = (base_url or os.environ.get("DIAGFID_LLM_BASE_URL")
                         or "https://api.openai.com/v1").rstrip("/")
        self.api_key = os.environ.get("DIAGFID_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        self.model = model or os.environ.get("DIAGFID_LLM_MODEL")
        self.temperature = temperature
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, dict] = {}
        if self.cache_path and self.cache_path.exists():
            for line in self.cache_path.read_text().splitlines():
                rec = json.loads(line)
                self._cache[rec["key"]] = rec
        self.log: list[dict] = []

    def available(self) -> bool:
        return bool(self.model) and (bool(self.api_key) or bool(self._cache))

    def complete(self, messages: list[dict], seed: int = 0) -> str:
        req = {"model": self.model, "messages": messages, "temperature": self.temperature,
               "seed": seed, "max_tokens": self.max_tokens}
        key = stable_hash(req)
        if key in self._cache:
            self.log.append({"key": key, "cached": True})
            return self._cache[key]["response"]
        if not self.api_key:
            raise RuntimeError("LLM not configured: set DIAGFID_LLM_API_KEY and DIAGFID_LLM_MODEL")
        t0 = time.time()
        body = json.dumps(req).encode()
        http = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body, method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(http, timeout=self.timeout) as resp:
            out = json.loads(resp.read())
        text = out["choices"][0]["message"].get("content") or ""
        rec = {"key": key, "model": self.model, "request": req, "response": text,
               "usage": out.get("usage", {}), "seconds": time.time() - t0}
        self._cache[key] = rec
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        self.log.append({"key": key, "cached": False, "usage": rec["usage"],
                         "seconds": rec["seconds"]})
        return text


def extract_json(text: str):
    """Parse the first JSON object or array in a model reply (fenced or bare)."""
    if not isinstance(text, str):
        raise ValueError("no JSON found in reply")
    blocks = re.findall(r"```(?:json)?\s*(.*?)```", text, re.S)
    dec = json.JSONDecoder()
    last_err: Exception | None = None
    for blob in (blocks or [text]):
        start = min([i for i in (blob.find("{"), blob.find("[")) if i >= 0], default=-1)
        if start < 0:
            continue
        try:
            obj, _ = dec.raw_decode(blob[start:])
            return obj
        except json.JSONDecodeError as err:
            last_err = err
    if last_err is not None:
        raise last_err
    raise ValueError("no JSON found in reply")
