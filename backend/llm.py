"""Groq client. Every caller must work when this returns None (no key, rate limit, bad output)."""
import asyncio
import hashlib
import json
import logging

import httpx

from . import config
from .store import store

log = logging.getLogger(__name__)
URL = "https://api.groq.com/openai/v1/chat/completions"


def enabled():
    return bool(config.GROQ_API_KEY)


async def ask_json(name, system, user, schema, smart=False, max_tokens=1500, patience=0):
    """One structured-output call. Results are cached because the free tier allows few calls a day.

    patience: seconds worth waiting, once, when the limit per minute is reached."""
    if not enabled():
        return None
    model = config.GROQ_SMART_MODEL if smart else config.GROQ_FAST_MODEL
    key = "llm:" + hashlib.sha1(json.dumps([model, name, system, user, schema]).encode()).hexdigest()
    cached = store.get(key)
    if cached is not None:
        return cached
    body = {
        "model": model,
        "temperature": 0.1,
        "max_completion_tokens": max_tokens,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": name, "strict": True, "schema": schema}},
    }
    if "gpt-oss" in model:
        body["reasoning_effort"] = "low"
    try:
        async with httpx.AsyncClient(timeout=40) as http:
            headers = {"Authorization": f"Bearer {config.GROQ_API_KEY}"}
            response = await http.post(URL, json=body, headers=headers)
            wait = response.headers.get("retry-after", "") if response.status_code == 429 else ""
            if wait.isdigit() and int(wait) <= patience:
                await asyncio.sleep(int(wait) + 0.5)
                response = await http.post(URL, json=body, headers=headers)
        response.raise_for_status()
        value = json.loads(response.json()["choices"][0]["message"]["content"])
    except httpx.HTTPStatusError as exc:
        log.warning("Groq %s failed: HTTP %s %s", name, exc.response.status_code, exc.response.text[:300])
        return None
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
        log.warning("Groq %s failed: %s", name, type(exc).__name__)
        return None
    store.put(key, value, days=30)
    return value


def obj(**properties):
    """JSON schema object in the form strict mode requires."""
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def arr(items):
    return {"type": "array", "items": items}


TEXT = {"type": "string"}
