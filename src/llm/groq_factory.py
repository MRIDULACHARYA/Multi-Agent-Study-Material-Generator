"""Centralized factory for Groq OpenAI-compatible generation clients and config."""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Optional, TypeVar

from openai import AsyncOpenAI, BadRequestError, LengthFinishReasonError, OpenAI
from pydantic import BaseModel

from config.settings import get_settings

logger = logging.getLogger(__name__)

ModelT = TypeVar("ModelT", bound=BaseModel)
DEFAULT_GROQ_MAX_COMPLETION_TOKENS = 8192


def is_length_limit_error(exc: BaseException) -> bool:
    """Return True when an exception indicates response truncation due to token length limit."""
    seen: set[int] = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, LengthFinishReasonError):
            return True
        msg = str(cur).lower()
        if any(
            marker in msg
            for marker in (
                "length limit was reached",
                "lengthfinishreasonerror",
                "finish_reason='length'",
                'finish_reason="length"',
                "max_completion_tokens",
            )
        ):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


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
    max_completion_tokens: Optional[int] = None,
) -> dict[str, Any]:
    """Return CrewAI OpenAI-compatible configuration targeting Groq's official endpoint."""
    settings = get_settings()
    resolved_key = resolve_groq_api_key(api_key)
    resolved_max_tokens = (
        max_completion_tokens
        if max_completion_tokens is not None
        else settings.groq_max_completion_tokens
    )
    return {
        "model": model or settings.groq_model,
        "provider": "openai",
        "base_url": base_url or settings.groq_base_url,
        "api_key": resolved_key,
        "temperature": temperature,
        "max_completion_tokens": resolved_max_tokens,
    }


def get_groq_client(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: float = 45.0,
    max_retries: int = 1,
) -> OpenAI:
    """Create a synchronous OpenAI-compatible client pointed at Groq."""
    settings = get_settings()
    resolved_key = resolve_groq_api_key(api_key)
    return OpenAI(
        api_key=resolved_key,
        base_url=base_url or settings.groq_base_url,
        timeout=timeout,
        max_retries=max_retries,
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
    max_completion_tokens: Optional[int] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    client: Optional[OpenAI] = None,
) -> ModelT:
    """Invoke Groq Chat Completions with structured Pydantic parsing and 1 length-limit retry."""
    settings = get_settings()
    resolved_model = model or settings.groq_model
    resolved_max_tokens = max(
        max_completion_tokens
        if max_completion_tokens is not None
        else settings.groq_max_completion_tokens,
        DEFAULT_GROQ_MAX_COMPLETION_TOKENS,
    )
    resolved_client = client or get_groq_client(api_key=api_key, base_url=base_url)

    for attempt in range(2):
        active_system_prompt = (
            system_prompt
            if attempt == 0
            else (
                f"{system_prompt} Keep every field concise (1-2 short sentences) "
                "so the complete JSON response finishes well within the token limit."
            )
        )
        messages = [
            {"role": "system", "content": active_system_prompt},
            {"role": "user", "content": prompt},
        ]

        try:
            parsed_completion = resolved_client.beta.chat.completions.parse(
                model=resolved_model,
                temperature=temperature,
                max_completion_tokens=resolved_max_tokens,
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
            break
        except Exception as exc:
            if not is_length_limit_error(exc):
                raise
            logger.warning(
                "Groq structured parse hit token length limit on attempt %d; %s.",
                attempt + 1,
                "retrying once concisely" if attempt == 0 else "falling back to json_object",
            )
            if attempt == 0:
                continue

    schema_prompt = (
        f"{prompt}\n\n"
        "Respond with a concise single JSON object matching this schema:\n"
        f"{json.dumps(response_model.model_json_schema())}"
    )
    completion = resolved_client.chat.completions.create(
        model=resolved_model,
        temperature=temperature,
        max_completion_tokens=resolved_max_tokens,
        messages=[
            {
                "role": "system",
                "content": (
                    f"{system_prompt} Keep values concise so the JSON is complete and never truncated."
                ),
            },
            {"role": "user", "content": schema_prompt},
        ],
        response_format={"type": "json_object"},
    )
    content = completion.choices[0].message.content or ""
    return response_model.model_validate_json(_strip_json_fences(content))
