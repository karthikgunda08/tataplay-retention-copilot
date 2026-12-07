"""llm_client.py -- Reliable chat-completion client for mock_llm.py and optional live OpenRouter mode."""

import os
import time
import requests
import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3
DEFAULT_MODEL = "openai/gpt-4o-mini"

# Counters and metadata for diagnostics/reporting
STATS = {
    "rate_limits_recovered": 0,
    "last_finish_reason": None,
}


def reset_stats():
    """Reset the client's rate-limit and finish-reason tracking counters."""
    STATS["rate_limits_recovered"] = 0
    STATS["last_finish_reason"] = None


def call_llm(messages, temperature=0.0, max_tokens=300, model=DEFAULT_MODEL):
    """Send a chat-completion request to mock_llm (default) or a live OpenRouter endpoint.

    When LLM_MODE=live is set in the environment, uses requests.post against mock_llm.URL
    with OPENROUTER_API_KEY read from the environment. Retries up to 3 times on HTTP 429
    using exponential backoff (BASE_DELAY * 2**n) and raises immediately on 400, 401, or 404.
    """
    live_mode = os.getenv("LLM_MODE", "mock").lower() == "live"
    if live_mode:
        api_key = os.getenv("OPENROUTER_API_KEY", "")
        if not api_key:
            raise ValueError("LLM_MODE=live requires OPENROUTER_API_KEY in the environment.")
        post_fn = requests.post
    else:
        api_key = "mock-key"
        post_fn = mock_llm.post

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for attempt in range(MAX_RETRIES + 1):
        resp = post_fn(mock_llm.URL, headers=headers, json=payload, timeout=30)

        if resp.status_code == 200:
            data = resp.json()
            choice = data["choices"][0]
            finish_reason = choice.get("finish_reason")
            STATS["last_finish_reason"] = finish_reason
            if finish_reason == "length":
                # Noted for callers and logs when output is truncated by max_tokens
                pass
            return choice["message"]["content"]

        if resp.status_code == 429:
            if attempt < MAX_RETRIES:
                STATS["rate_limits_recovered"] += 1
                time.sleep(BASE_DELAY * (2 ** attempt))
                continue
            raise RuntimeError(f"Rate limit (429) persisted after {MAX_RETRIES} retries.")

        if resp.status_code in (400, 401, 404):
            raise RuntimeError(f"HTTP {resp.status_code} error from LLM endpoint: {resp.json()}")

        raise RuntimeError(f"Unexpected HTTP {resp.status_code}: {resp.text}")