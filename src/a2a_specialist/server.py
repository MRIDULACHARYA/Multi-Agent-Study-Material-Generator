"""Standalone FastAPI server exposing the Verification Specialist via the A2A protocol."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from a2a.helpers.proto_helpers import (
    get_data_parts,
    get_message_text,
    new_task_from_user_message,
    new_text_message,
    new_text_part,
)
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import (
    add_a2a_routes_to_fastapi,
    create_agent_card_routes,
    create_jsonrpc_routes,
)
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    Role,
    TaskState,
)
from a2a.utils.constants import PROTOCOL_VERSION_1_0, TransportProtocol

from config.settings import get_settings
from src.a2a_specialist.models import A2AVerificationRequest
from src.a2a_specialist.verifier_logic import run_specialist_verification


def build_agent_card(base_url: str) -> AgentCard:
    """Construct the official A2A Agent Card describing specialist capabilities."""
    clean_url = base_url.rstrip("/")
    return AgentCard(
        name="Academic Evidence & Citation Specialist",
        description=(
            "Independent A2A specialist agent that audits study notes, MCQs, and "
            "descriptive questions against retrieved RAG passages for factual accuracy, "
            "unsupported claims, and source/page citation validity."
        ),
        version="1.0.0",
        supported_interfaces=[
            AgentInterface(
                url=f"{clean_url}/",
                protocol_binding=TransportProtocol.JSONRPC.value,
                protocol_version=PROTOCOL_VERSION_1_0,
            )
        ],
        capabilities=AgentCapabilities(
            streaming=False,
            push_notifications=False,
        ),
        default_input_modes=["application/json", "text/plain"],
        default_output_modes=["application/json", "text/plain"],
        skills=[
            AgentSkill(
                id="verify_study_materials",
                name="Verify Study Materials & Quiz Grounding",
                description=(
                    "Audits generated study notes and quiz items against RAG passages, "
                    "classifying each item as SUPPORTED, PARTIALLY_SUPPORTED, or UNSUPPORTED "
                    "with reasoning and relevant source pages."
                ),
                tags=["verification", "rag", "citations", "fact-checking", "education"],
                examples=[
                    "Verify MCQs and study notes against operating_systems_scheduling.pdf passages."
                ],
            )
        ],
    )


class SpecialistAgentExecutor(AgentExecutor):
    """A2A AgentExecutor delegating incoming tasks to the specialist verifier."""

    @staticmethod
    def _parse_request(context: RequestContext) -> A2AVerificationRequest:
        if context.message is None:
            raise ValueError("Incoming A2A request contains no message.")

        data_parts = get_data_parts(context.message.parts)
        if data_parts and isinstance(data_parts[0], dict):
            return A2AVerificationRequest.model_validate(data_parts[0])

        raw_text = get_message_text(context.message).strip()
        if not raw_text:
            raise ValueError("Incoming A2A message contains neither data nor JSON text.")
        return A2AVerificationRequest.model_validate(json.loads(raw_text))

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        if context.current_task is None and context.message is not None:
            await event_queue.enqueue_event(new_task_from_user_message(context.message))

        task_id = context.task_id or "a2a-task"
        context_id = context.context_id or "a2a-context"
        updater = TaskUpdater(event_queue=event_queue, task_id=task_id, context_id=context_id)

        await updater.start_work(
            message=new_text_message(
                "Auditing study materials and quiz items against RAG passages.",
                context_id=context_id,
                task_id=task_id,
                role=Role.ROLE_AGENT,
            ),
        )

        try:
            req = self._parse_request(context)
            report = await asyncio.to_thread(run_specialist_verification, req)
        except Exception as exc:
            await updater.update_status(
                TaskState.TASK_STATE_FAILED,
                message=new_text_message(
                    f"Specialist verification failed: {exc}",
                    context_id=context_id,
                    task_id=task_id,
                    role=Role.ROLE_AGENT,
                ),
            )
            return

        await updater.add_artifact(
            parts=[new_text_part(report.model_dump_json(), media_type="application/json")],
            name="verification_report",
            last_chunk=True,
        )
        await updater.update_status(
            TaskState.TASK_STATE_COMPLETED,
            message=new_text_message(
                report.summary,
                context_id=context_id,
                task_id=task_id,
                role=Role.ROLE_AGENT,
            ),
        )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        task_id = context.task_id or "a2a-task"
        context_id = context.context_id or "a2a-context"
        updater = TaskUpdater(event_queue=event_queue, task_id=task_id, context_id=context_id)
        await updater.update_status(
            TaskState.TASK_STATE_CANCELED,
            message=new_text_message(
                "Verification task canceled by client.",
                context_id=context_id,
                task_id=task_id,
                role=Role.ROLE_AGENT,
            ),
        )


def create_a2a_fastapi_app(base_url: Optional[str] = None) -> FastAPI:
    """Create a FastAPI application serving the A2A Agent Card and JSON-RPC endpoints."""
    settings = get_settings()
    resolved_url = base_url or settings.a2a_server_url

    agent_card = build_agent_card(resolved_url)
    task_store = InMemoryTaskStore()
    request_handler = DefaultRequestHandler(
        agent_executor=SpecialistAgentExecutor(),
        task_store=task_store,
        agent_card=agent_card,
    )

    app = FastAPI(
        title="A2A Verification Specialist Server",
        version="1.0.0",
        description="Standalone A2A protocol server for evidence and citation verification.",
    )

    @app.get("/health")
    async def health_check() -> dict[str, str]:
        return {
            "status": "ok",
            "agent": agent_card.name,
            "protocol": "A2A",
            "a2a_version": PROTOCOL_VERSION_1_0,
        }

    add_a2a_routes_to_fastapi(
        app,
        agent_card_routes=create_agent_card_routes(agent_card=agent_card),
        jsonrpc_routes=create_jsonrpc_routes(request_handler=request_handler, rpc_url="/"),
    )
    return app


def main() -> None:
    """CLI entrypoint to run the A2A Specialist Server in its own process."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Run standalone A2A Verification Specialist server.")
    parser.add_argument("--host", default=settings.a2a_server_host)
    parser.add_argument("--port", type=int, default=settings.a2a_server_port)
    parser.add_argument(
        "--base-url",
        default=None,
        help="Public base URL advertised in the Agent Card (defaults to http://host:port).",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "gemini", "heuristic"],
        default=os.getenv("A2A_VERIFIER_MODE", "auto"),
        help="Verification engine mode for the specialist server.",
    )
    args = parser.parse_args()

    os.environ["A2A_VERIFIER_MODE"] = args.mode
    advertised_url = args.base_url or f"http://{args.host}:{args.port}"
    app = create_a2a_fastapi_app(base_url=advertised_url)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
