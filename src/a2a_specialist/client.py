"""Official A2A protocol client for discovering and querying the specialist server."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from typing import Any, Coroutine, Optional, TypeVar

import httpx
from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
from a2a.client.errors import A2AClientTimeoutError, AgentCardResolutionError
from a2a.helpers.proto_helpers import (
    get_artifact_text,
    get_data_parts,
    get_message_text,
    new_text_message,
)
from a2a.types import (
    AgentCard,
    Role,
    SendMessageRequest,
    StreamResponse,
    Task,
    TaskState,
)

from config.settings import get_settings
from src.a2a_specialist.models import A2AVerificationRequest, A2AVerificationResponse

T = TypeVar("T")


class A2AClientError(RuntimeError):
    """Base exception for A2A client communication errors."""


class A2AConnectionError(A2AClientError):
    """Raised when the remote A2A specialist server is unreachable."""


class A2ATimeoutError(A2AClientError):
    """Raised when an A2A request or Agent Card lookup times out."""


class A2AProtocolError(A2AClientError):
    """Raised when the A2A specialist returns a failed task or malformed payload."""


def _run_coro_sync(coro: Coroutine[Any, Any, T]) -> T:
    """Execute an async coroutine safely from synchronous code (including Jupyter/Colab/Streamlit)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(asyncio.run, coro)
        return future.result()


def _extract_response_from_events(events: list[StreamResponse]) -> A2AVerificationResponse:
    """Extract A2AVerificationResponse from A2A StreamResponse task artifacts or messages."""
    if not events:
        raise A2AProtocolError("A2A server returned no response events.")

    last_task: Optional[Task] = None
    last_message_text = ""

    for event in events:
        if event.HasField("task"):
            last_task = event.task
        elif event.HasField("message"):
            msg = event.message
            data_parts = get_data_parts(msg.parts)
            if data_parts and isinstance(data_parts[0], dict):
                return A2AVerificationResponse.model_validate(data_parts[0])
            text = get_message_text(msg).strip()
            if text:
                last_message_text = text

    if last_task is not None:
        if last_task.status.state in {
            TaskState.TASK_STATE_FAILED,
            TaskState.TASK_STATE_REJECTED,
            TaskState.TASK_STATE_CANCELED,
        }:
            err_msg = get_message_text(last_task.status.message) if last_task.status.HasField("message") else ""
            raise A2AProtocolError(
                f"A2A task ended in state {TaskState.Name(last_task.status.state)}: {err_msg}"
            )

        for artifact in last_task.artifacts:
            data_parts = get_data_parts(artifact.parts)
            if data_parts and isinstance(data_parts[0], dict):
                return A2AVerificationResponse.model_validate(data_parts[0])
            text = get_artifact_text(artifact).strip()
            if text:
                return A2AVerificationResponse.model_validate(json.loads(text))

        if last_task.status.HasField("message"):
            status_text = get_message_text(last_task.status.message).strip()
            if status_text.startswith("{"):
                return A2AVerificationResponse.model_validate(json.loads(status_text))

    if last_message_text.startswith("{"):
        return A2AVerificationResponse.model_validate(json.loads(last_message_text))

    raise A2AProtocolError("A2A response did not contain a valid verification report artifact.")


class A2ASpecialistClient:
    """HTTP client communicating with the separate-process A2A Verification Specialist."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
    ) -> None:
        settings = get_settings()
        self.base_url = (base_url or settings.a2a_server_url).rstrip("/")
        self.timeout_seconds = (
            timeout_seconds if timeout_seconds is not None else settings.a2a_timeout_seconds
        )

    async def discover_agent_card_async(self) -> AgentCard:
        """Fetch and validate the specialist's Agent Card via /.well-known/agent-card.json."""
        timeout = httpx.Timeout(self.timeout_seconds)
        try:
            async with httpx.AsyncClient(timeout=timeout) as http_client:
                resolver = A2ACardResolver(httpx_client=http_client, base_url=self.base_url)
                return await resolver.get_agent_card()
        except httpx.TimeoutException as exc:
            raise A2ATimeoutError(
                f"Timed out discovering A2A Agent Card at {self.base_url}"
            ) from exc
        except AgentCardResolutionError as exc:
            cause = exc.__cause__
            if isinstance(cause, httpx.TimeoutException):
                raise A2ATimeoutError(
                    f"Timed out resolving A2A Agent Card at {self.base_url}: {exc}"
                ) from exc
            raise A2AConnectionError(
                f"Failed to resolve A2A Agent Card at {self.base_url}: {exc}"
            ) from exc
        except httpx.HTTPError as exc:
            raise A2AConnectionError(
                f"HTTP error connecting to A2A specialist at {self.base_url}: {exc}"
            ) from exc

    async def verify_async(self, request: A2AVerificationRequest) -> A2AVerificationResponse:
        """Discover the A2A specialist via Agent Card and send a JSON-RPC verification task."""
        timeout = httpx.Timeout(self.timeout_seconds)
        try:
            async with httpx.AsyncClient(timeout=timeout) as http_client:
                resolver = A2ACardResolver(httpx_client=http_client, base_url=self.base_url)
                card = await resolver.get_agent_card()

                client = ClientFactory(
                    ClientConfig(streaming=False, httpx_client=http_client)
                ).create(card)
                try:
                    msg = new_text_message(
                        request.model_dump_json(),
                        media_type="application/json",
                        role=Role.ROLE_USER,
                    )
                    events: list[StreamResponse] = []
                    async for event in client.send_message(SendMessageRequest(message=msg)):
                        events.append(event)
                finally:
                    await client.close()

            return _extract_response_from_events(events)
        except A2AClientError:
            raise
        except A2AClientTimeoutError as exc:
            raise A2ATimeoutError(
                f"A2A verification request timed out after {self.timeout_seconds}s at {self.base_url}: {exc}"
            ) from exc
        except httpx.TimeoutException as exc:
            raise A2ATimeoutError(
                f"A2A verification request timed out after {self.timeout_seconds}s at {self.base_url}"
            ) from exc
        except AgentCardResolutionError as exc:
            if isinstance(exc.__cause__, httpx.TimeoutException):
                raise A2ATimeoutError(
                    f"A2A Agent Card discovery timed out at {self.base_url}: {exc}"
                ) from exc
            raise A2AConnectionError(
                f"Unable to reach A2A specialist at {self.base_url}: {exc}"
            ) from exc
        except httpx.HTTPError as exc:
            raise A2AConnectionError(
                f"A2A transport error communicating with {self.base_url}: {exc}"
            ) from exc
        except Exception as exc:
            msg_lower = str(exc).lower()
            if (
                isinstance(exc.__cause__, httpx.TimeoutException)
                or "timeout" in msg_lower
                or "timed out" in msg_lower
            ):
                raise A2ATimeoutError(f"A2A request timed out: {exc}") from exc
            if "connect" in msg_lower or "refused" in msg_lower:
                raise A2AConnectionError(f"A2A connection failed: {exc}") from exc
            raise A2AProtocolError(f"A2A verification protocol error: {exc}") from exc

    def discover_agent_card(self) -> AgentCard:
        """Synchronous wrapper for Agent Card discovery."""
        return _run_coro_sync(self.discover_agent_card_async())

    def verify(self, request: A2AVerificationRequest) -> A2AVerificationResponse:
        """Synchronous wrapper for sending a verification request over A2A."""
        return _run_coro_sync(self.verify_async(request))
