"""All LLM access for the project lives here: retries, throttling and a disk cache.

Why this file matters for a free-tier key:
  - every call is cached on disk (.llm_cache.jsonl), so re-running after a crash or a quota error
    costs nothing for the work that already finished
  - calls are spaced out (MIN_INTERVAL seconds) so we don't trip the per-minute limit
  - 429 / 503 / timeouts are retried with exponential backoff
  - a *daily* quota error stops immediately (retrying is pointless) and is reported clearly
"""
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    timeout=30,
    max_retries=0,  # we do our own retries below
)
MODEL = os.getenv("MODEL", "gemini-3.1-flash-lite")
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "v1")   # default for the API / plain pytest runs
MIN_INTERVAL = float(os.getenv("MIN_INTERVAL", "4"))  # seconds between real API calls (~15/min)
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "8"))
USE_CACHE = os.getenv("NO_CACHE", "0") != "1"
CACHE_FILE = ROOT / ".llm_cache.jsonl"

STATS = {"api_calls": 0, "cache_hits": 0}
STATE = {"quota_exhausted": False}


class DailyQuotaExceeded(RuntimeError):
    """The daily free-tier quota is used up. Retrying today is pointless."""


class InfraError(RuntimeError):
    """The API stayed unavailable after all retries (not a quality problem)."""


# ---------------- cache ----------------
_cache: dict = {}
_lock = threading.Lock()
_last_call = [0.0]


def _load_cache():
    if USE_CACHE and CACHE_FILE.exists():
        for line in CACHE_FILE.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                _cache[rec["key"]] = rec["value"]
            except Exception:
                continue  # a half-written last line (Ctrl+C) is simply ignored


_load_cache()


def _key(model, system, user, temperature) -> str:
    return hashlib.sha256(json.dumps([model, system, user, temperature]).encode("utf-8")).hexdigest()


def _remember(key, value):
    if not USE_CACHE:
        return
    _cache[key] = value
    with open(CACHE_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")


def _throttle():
    with _lock:
        wait = _last_call[0] + MIN_INTERVAL - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.monotonic()


def quota_exhausted() -> bool:
    return STATE["quota_exhausted"]


def _is_daily_quota_error(error: Exception) -> bool:
    normalized = re.sub(r"[\s_-]+", "", str(error)).lower()
    return "perday" in normalized or "dailyquota" in normalized


# ---------------- the one function everything calls ----------------

def chat_full(system: str, user: str, model: str = None, temperature: float = 0.0) -> dict:
    """Returns {"text", "tokens", "latency_ms"}. Cached; retried; throttled."""
    model = model or MODEL
    key = _key(model, system, user, temperature)
    if USE_CACHE and key in _cache:
        STATS["cache_hits"] += 1
        return _cache[key]

    last_err = None
    for attempt in range(MAX_RETRIES):
        _throttle()
        try:
            start = time.time()
            resp = client.chat.completions.create(
                model=model,
                temperature=temperature,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
            )
            STATS["api_calls"] += 1
            value = {
                "text": resp.choices[0].message.content or "",
                "tokens": resp.usage.total_tokens if resp.usage else 0,
                "latency_ms": (time.time() - start) * 1000,
            }
            _remember(key, value)
            return value
        except (RateLimitError, InternalServerError, APIConnectionError, APITimeoutError) as e:
            last_err = e
            if isinstance(e, RateLimitError) and _is_daily_quota_error(e):
                STATE["quota_exhausted"] = True
                raise DailyQuotaExceeded(
                    f"daily quota used up for {model}. Everything finished so far is cached - "
                    "rerun the same command after the quota resets (or switch MODEL/JUDGE_MODEL)."
                ) from e
            wait = min(120, 10 * 2 ** attempt)
            print(f"  [{type(e).__name__}] retry {attempt + 1}/{MAX_RETRIES} in {wait}s")
            time.sleep(wait)
    raise InfraError(f"{model} still failing after {MAX_RETRIES} tries: {type(last_err).__name__}")


def chat(system: str, user: str, model: str = None, temperature: float = 0.0) -> str:
    return chat_full(system, user, model, temperature)["text"]


# ---------------- the app itself ----------------
_prompts: dict = {}


def get_prompt(version: str) -> str:
    if version not in _prompts:
        _prompts[version] = (ROOT / "prompts" / f"{version}.txt").read_text(encoding="utf-8")
    return _prompts[version]


def answer(question: str, context: str, prompt_version: str = None) -> dict:
    """Answer one question from one context using the chosen prompt version."""
    system = get_prompt(prompt_version or PROMPT_VERSION)
    r = chat_full(system, f"Context:\n{context}\n\nQuestion: {question}")
    return {"answer": r["text"], "latency_ms": r["latency_ms"], "tokens": r["tokens"]}