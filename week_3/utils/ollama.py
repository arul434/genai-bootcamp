"""Helpers for working with the local Ollama runtime."""

from __future__ import annotations

import json
from collections import OrderedDict
from typing import List
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

OLLAMA_TAGS_ENDPOINT = "http://localhost:11434/api/tags"
DEFAULT_TIMEOUT = 2


def list_local_models(timeout: float = DEFAULT_TIMEOUT) -> List[str]:
    """Return the sorted set of model tags (including versions) from the local Ollama runtime."""
    try:
        with urlopen(OLLAMA_TAGS_ENDPOINT, timeout=timeout) as response:  # nosec: B310
            payload = json.load(response)
    except (URLError, HTTPError, json.JSONDecodeError, TimeoutError, ValueError):
        return []

    models = payload.get("models") or []
    names = OrderedDict[str, None]()
    for entry in models:
        for key in ("name", "model"):
            value = (entry.get(key) or "").strip()
            if value:
                names.setdefault(value, None)
        for alias in entry.get("aliases") or []:
            alias_value = (alias or "").strip()
            if alias_value:
                names.setdefault(alias_value, None)

    return sorted(names.keys())

