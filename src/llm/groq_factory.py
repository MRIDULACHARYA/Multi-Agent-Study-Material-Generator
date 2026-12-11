"""Centralized factory for Groq OpenAI-compatible generation clients and config."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Optional, TypeVar

from openai import AsyncOpenAI, BadRequestError, OpenAI
from pydantic import BaseModel

from config.settings import get_settings

ModelT = TypeVar("ModelT", bound=BaseModel)


def _strip_json_fences(raw_text: str) -> str:
    """Strip markdown code fences and isolate the outermost JSON object."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    brace_match = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
    if brace_match:
        return brace_match.group(1).strip()
    return cleaned


def resolve_groq_api_key(api_key: Optional[str] = None) -> str:
    """Resolve and export GROQ_API_KEY for downstream OpenAI-compatible SDKs."""
    settings = get_settings()
    key = api_key or settings.require_groq_key()
    os.environ.setdefault("GROQ_API_KEY", key)
    return key


def get_groq_llm_config(
    model: Optional[str] = None,
    temperature: float = 0.2,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> dict[str, Any]:
    """Return CrewAI OpenAI-compatible configuration targeting Groq's official endpoint."""
    settings = get_settings()
    resolved_key = resolve_groq_api_key(api_key)
    return {
        "model": model or settings.groq_model,
        "provider": "openai",
        "base_url": base_url or settings.groq_base_url,
        "api_key": resolved_key,
        "temperature": temperature,
    }


def get_groq_client(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> OpenAI:
    """Create a synchronous OpenAI-compatible client pointed at Groq."""
    settings = get_settings()
    resolved_key = resolve_groq_api_key(api_key)
    return OpenAI(
        api_key=resolved_key,
        base_url=base_url or settings.groq_base_url,
    )


def get_groq_async_client(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> AsyncOpenAI:
    """Create an asynchronous OpenAI-compatible client pointed at Groq."""
    settings = get_settings()
    resolved_key = resolve_groq_api_key(api_key)
    return AsyncOpenAI(
        api_key=resolved_key,
        base_url=base_url or settings.groq_base_url,
    )


def invoke_groq_structured(
    prompt: str,
    response_model: type[ModelT],
    *,
    system_prompt: str = "Return strictly valid JSON matching the requested schema.",
    model: Optional[str] = None,
    temperature: float = 0.0,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    client: Optional[OpenAI] = None,
) -> ModelT:
    """Invoke Groq Chat Completions with structured Pydantic parsing and JSON fallback."""
    settings = get_settings()
    resolved_model = model or settings.groq_model
    resolved_client = client or get_groq_client(api_key=api_key, base_url=base_url)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]

    try:
        parsed_completion = resolved_client.beta.chat.completions.parse(
            model=resolved_model,
            temperature=temperature,
            messages=messages,  # type: ignore[arg-type]
            response_format=response_model,
        )
        parsed = parsed_completion.choices[0].message.parsed
        if parsed is not None:
            return parsed
        raw_content = parsed_completion.choices[0].message.content or ""
        if raw_content:
            return response_model.model_validate_json(_strip_json_fences(raw_content))
    except BadRequestError:
        pass

    schema_prompt = (
        f"{prompt}\n\n"
        f"IMPORTANT: Respond with a single JSON object matching this JSON Schema:\n"
        f"{json.dumps(response_model.model_json_schema(), indent=2)}"
    )
    completion = resolved_client.chat.completions.create(
        model=resolved_model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": schema_prompt},
        ],
        response_format={"type": "json_object"},
    )
    content = completion.choices[0].message.content or ""
    return response_model.model_validate_json(_strip_json_fences(content))
