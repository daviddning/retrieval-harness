"""Minimal OpenAI-compatible chat client for the DeepSeek API (no SDK).

Key/base URL come from env vars, falling back to the repo .env (gitignored).
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_MODEL = "deepseek-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"


def _dotenv() -> dict[str, str]:
    out: dict[str, str] = {}
    if _ENV_PATH.is_file():
        for line in _ENV_PATH.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, val = line.split("=", 1)
                out[key.strip()] = val.strip().strip('"').strip("'")
    return out


def _setting(name: str, default: str = "") -> str:
    value = os.environ.get(name, "").strip()
    return value if value else _dotenv().get(name, default)


def chat(
    messages: list[dict],
    *,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.0,
    max_tokens: int = 800,
    json_mode: bool = False,
    thinking: bool = False,
    attempts: int = 3,
) -> str:
    """Return the assistant message content for a chat completion."""
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "thinking": {"type": "enabled" if thinking else "disabled"},
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    key = _setting("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY not set (environment or repo .env)")
    url = _setting("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL).rstrip("/") + "/chat/completions"

    last_err: Exception | None = None
    for attempt in range(attempts):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:300]
            last_err = RuntimeError(f"HTTP {exc.code}: {body}")
        except (
            urllib.error.URLError,
            TimeoutError,
            json.JSONDecodeError,
            KeyError,
            IndexError,
        ) as exc:
            last_err = exc
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"chat failed after {attempts} attempts: {last_err}")
