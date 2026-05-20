"""Minimal LangChain example for causality-sdk.

This example is intentionally lightweight for open-source SDK onboarding:
- uses only public SDK APIs
- runs without real model keys
- demonstrates callback wiring + active trace context

Run:
    python examples/langchain_example.py
"""

from __future__ import annotations

import asyncio

from causality_sdk import TracerConfig, configure, new_trace
from causality_sdk.interceptors.langchain import get_langchain_handler


class MockGeneration:
    def __init__(self, text: str) -> None:
        self.text = text
        self.generation_info = {"finish_reason": "stop"}


class MockLLMResult:
    def __init__(self, text: str) -> None:
        self.generations = [[MockGeneration(text)]]
        self.llm_output = {
            "token_usage": {
                "prompt_tokens": 8,
                "completion_tokens": 12,
                "total_tokens": 20,
            }
        }


async def main() -> None:
    tracer = configure(
        TracerConfig(
            agent_id="langchain-minimal",
            tenant_id="demo-tenant",
            source_framework="langchain",
            # Optional: set if you have a running ingest API.
            # api_url="http://localhost:8000",
        )
    )

    await tracer.start()
    try:
        handler = get_langchain_handler(tracer)

        with new_trace(agent_id="langchain-minimal", tenant_id="demo-tenant"):
            # Simulate standard LangChain callback lifecycle.
            from uuid import uuid4

            run_id = uuid4()
            handler.on_chat_model_start(
                serialized={
                    "id": ["langchain_community", "chat_models", "ChatOpenAI"],
                    "kwargs": {"model_name": "gpt-4o-mini", "temperature": 0.0},
                },
                messages=[
                    [
                        type("HumanMessage", (), {"type": "human", "content": "Say hello"})(),
                    ]
                ],
                run_id=run_id,
                parent_run_id=None,
            )
            handler.on_llm_new_token("Hello", run_id=run_id)
            handler.on_llm_new_token("!", run_id=run_id)
            handler.on_llm_end(MockLLMResult("Hello!"), run_id=run_id, parent_run_id=None)

        print(f"Events emitted: {tracer.total_emitted}")
        print("Minimal LangChain tracing complete")
    finally:
        await tracer.stop()


if __name__ == "__main__":
    asyncio.run(main())
