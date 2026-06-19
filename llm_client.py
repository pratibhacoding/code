"""
llm_client.py — Thin wrapper around the Anthropic Messages API.

Centralizing this in one module means claim_extractor.py and image_analyzer.py
don't duplicate request/response/JSON-parsing logic, and model choice / retry
behavior can be changed in one place.

Requires ANTHROPIC_API_KEY to be set in the environment. No key is ever
hardcoded here.
"""

import base64
import json
import os
import re
from typing import List, Optional

from config import DEFAULT_MODEL

try:
    import anthropic
except ImportError:  # pragma: no cover
    anthropic = None


def _get_client():
    if anthropic is None:
        raise RuntimeError(
            "The 'anthropic' package is not installed. Run: pip install anthropic"
        )
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set in the environment.")
    return anthropic.Anthropic(api_key=api_key)


def _extract_json(text: str) -> dict:
    """Models occasionally wrap JSON in prose or code fences despite instructions.
    Strip those defensively before parsing."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        text = match.group(0)
    return json.loads(text)


def call_text_json(system: str, user: str, model: str = DEFAULT_MODEL, max_tokens: int = 600) -> dict:
    """Send a text-only prompt and parse a strict-JSON response."""
    client = _get_client()
    resp = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    text = "".join(block.text for block in resp.content if block.type == "text")
    return _extract_json(text)


def _image_media_type(path: str) -> str:
    ext = path.lower().rsplit(".", 1)[-1]
    return {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "webp": "image/webp",
        "gif": "image/gif",
    }.get(ext, "image/jpeg")


def call_vision_json(
    system: str,
    user_text: str,
    image_paths: List[str],
    model: str = DEFAULT_MODEL,
    max_tokens: int = 600,
) -> dict:
    """Send one or more local images plus an instruction, parse a strict-JSON response."""
    client = _get_client()
    content = []
    for path in image_paths:
        with open(path, "rb") as f:
            data = base64.standard_b64encode(f.read()).decode("utf-8")
        content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": _image_media_type(path),
                    "data": data,
                },
            }
        )
    content.append({"type": "text", "text": user_text})

    resp = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": content}],
    )
    text = "".join(block.text for block in resp.content if block.type == "text")
    return _extract_json(text)
