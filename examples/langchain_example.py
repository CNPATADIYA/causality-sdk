"""LangChain integration examples for ReplayOS.

Demonstrates all three integration patterns:
  1. CausalityCallbackHandler  — pass to AgentExecutor / any chain
  2. TracedAgent wrapper        — zero-change wrapping of an existing agent
  3. Async chain with retriever — RAG tracing

Run with:
    REPLAY_API_URL=http://localhost:8000 python examples/langchain_example.py

The examples use mock LangChain objects so no real API key is required.
To use real LLMs, replace MockLLM / MockRetriever with real ones.
"""

import asyncio
import logging
import os
from typing import Any, Dict
from uuid import uuid4

from causality_sdk.agent import TracedAgent
from causality_sdk.core.context import async_new_trace
from causality_sdk.core.tracer import Tracer, TracerConfig
from causality_sdk.interceptors.langchain import (
    CausalityCallbackHandler,
    get_langchain_handler,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Minimal LangChain stubs (no real LangChain needed to run this file)
# ---------------------------------------------------------------------------

try:
    from langchain_core.callbacks.base import BaseCallbackHandler  # noqa: F401

    _LC_REAL = True
except ImportError:
    _LC_REAL = False
    logger.info("langchain-core not installed — using stub objects for demonstration")


class MockDocument:
    """Minimal stand-in for langchain_core.documents.Document."""

    def __init__(self, content: str, source: str = "mock", score: float = 0.9) -> None:
        self.page_content = content
        self.metadata = {"source": source, "score": score}


class MockGeneration:
    def __init__(self, text: str) -> None:
        self.text = text
        self.generation_info = {"finish_reason": "stop"}


class MockLLMResult:
    def __init__(self, text: str) -> None:
        self.generations = [[MockGeneration(text)]]
        self.llm_output = {
            "token_usage": {
                "prompt_tokens": 12,
                "completion_tokens": 24,
                "total_tokens": 36,
            }
        }


class MockAgentAction:
    def __init__(self, tool: str, tool_input: str, log: str = "") -> None:
        self.tool = tool
        self.tool_input = tool_input
        self.log = log


class MockAgentFinish:
    def __init__(self, output: str) -> None:
        self.return_values = {"output": output}
        self.log = output


# ---------------------------------------------------------------------------
# Tracer setup — ONE shared instance used across all examples
# ---------------------------------------------------------------------------


async def make_tracer() -> Tracer:
    """Create and start a tracer pointing at the ReplayOS API (or mock URL)."""
    config = TracerConfig(
        agent_id="langchain-demo-agent",
        tenant_id="acme-corp",
        api_url=os.getenv("REPLAY_API_URL", "http://localhost:8000"),
        api_key=os.getenv("REPLAY_API_KEY", "dev-key"),
    )
    tracer = Tracer(config)
    await tracer.start()
    return tracer


# ---------------------------------------------------------------------------
# Example 1: CausalityCallbackHandler with AgentExecutor-style callbacks
# ---------------------------------------------------------------------------


async def example_callback_handler(tracer: Tracer) -> None:
    """Show the callback handler receiving real LangChain-shaped events."""
    print("\n" + "=" * 68)
    print("EXAMPLE 1: CausalityCallbackHandler")
    print("=" * 68)

    handler = CausalityCallbackHandler(tracer=tracer, emit_chain_events=True)
    uuid4()
    parent_run_id = uuid4()

    async with async_new_trace(agent_id="langchain-agent", tenant_id="acme-corp"):
        # Simulate: AgentExecutor calls handler on every lifecycle event

        # 1. Chain start
        handler.on_chain_start(
            {"id": ["langchain_core", "runnables", "RunnableSequence"]},
            inputs={"input": "What is the boiling point of water?"},
            run_id=parent_run_id,
            parent_run_id=None,
        )

        # 2. Chat model start (GPT-4, Claude, etc.)
        llm_run = uuid4()
        handler.on_chat_model_start(
            serialized={
                "id": ["langchain_community", "chat_models", "ChatOpenAI"],
                "kwargs": {"model_name": "gpt-4o", "temperature": 0.0},
            },
            messages=[
                [
                    type("SystemMessage", (), {"type": "system", "content": "You are helpful."})(),
                    type(
                        "HumanMessage",
                        (),
                        {"type": "human", "content": "What is the boiling point of water?"},
                    )(),
                ]
            ],
            run_id=llm_run,
            parent_run_id=parent_run_id,
        )

        # 3. Streaming tokens
        for token in ["100", "°C", " at", " sea", " level", "."]:
            handler.on_llm_new_token(token, run_id=llm_run)

        # 4. LLM end — streaming tokens are joined automatically
        handler.on_llm_end(
            MockLLMResult("100°C at sea level."),
            run_id=llm_run,
            parent_run_id=parent_run_id,
        )

        # 5. Tool call
        tool_run = uuid4()
        handler.on_tool_start(
            {"name": "unit_converter", "description": "Converts between units"},
            input_str='{"value": 100, "from": "celsius", "to": "fahrenheit"}',
            run_id=tool_run,
            parent_run_id=llm_run,
        )
        handler.on_tool_end("212°F", run_id=tool_run, parent_run_id=llm_run)

        # 6. Agent action + finish
        handler.on_agent_action(
            MockAgentAction("unit_converter", {"value": 100}, "I need to convert 100°C"),
            run_id=uuid4(),
            parent_run_id=parent_run_id,
        )
        handler.on_agent_finish(
            MockAgentFinish("Water boils at 100°C (212°F)."),
            run_id=uuid4(),
            parent_run_id=parent_run_id,
        )

        # 7. Chain end
        handler.on_chain_end(
            {"output": "Water boils at 100°C (212°F)."},
            run_id=parent_run_id,
            parent_run_id=None,
        )

    print(f"  Events emitted: {tracer.total_emitted}")
    print("  Causality chain: chain → llm → tool → agent_action → agent_finish")
    print("  Streaming tokens: joined automatically in on_llm_end")
    print("  ✓ CausalityCallbackHandler example complete")


# ---------------------------------------------------------------------------
# Example 2: Retriever tracing
# ---------------------------------------------------------------------------


async def example_retriever(tracer: Tracer) -> None:
    """Show retriever (RAG) tracing — documents, scores, metadata captured."""
    print("\n" + "=" * 68)
    print("EXAMPLE 2: Retriever (RAG) Tracing")
    print("=" * 68)

    handler = get_langchain_handler(tracer=tracer)

    async with async_new_trace(agent_id="rag-agent", tenant_id="acme-corp"):
        ret_run = uuid4()

        handler.on_retriever_start(
            {"id": ["langchain_community", "retrievers", "FAISSRetriever"]},
            query="What is quantum entanglement?",
            run_id=ret_run,
            parent_run_id=None,
        )

        # Simulate retrieved documents (LangChain Document objects)
        docs = [
            MockDocument(
                "Quantum entanglement is a physical phenomenon…",
                source="wikipedia/quantum_entanglement",
                score=0.97,
            ),
            MockDocument(
                "Entangled particles share quantum state regardless of distance…",
                source="arxiv/2301.12345",
                score=0.91,
            ),
        ]

        handler.on_retriever_end(docs, run_id=ret_run, parent_run_id=None)

    print(f"  Events emitted: {tracer.total_emitted}")
    print("  Docs captured: 2 with relevance scores and source metadata")
    print("  ✓ Retriever example complete")


# ---------------------------------------------------------------------------
# Example 3: Error handling — on_llm_error still emits event
# ---------------------------------------------------------------------------


async def example_error_handling(tracer: Tracer) -> None:
    """Show that failed LLM calls still produce an event."""
    print("\n" + "=" * 68)
    print("EXAMPLE 3: Error Handling")
    print("=" * 68)

    handler = CausalityCallbackHandler(tracer=tracer)

    async with async_new_trace(agent_id="error-agent", tenant_id="acme-corp"):
        run_id = uuid4()

        handler.on_chat_model_start(
            {"id": ["ChatOpenAI"], "kwargs": {"model_name": "gpt-4o"}},
            messages=[
                [
                    type("HumanMessage", (), {"type": "human", "content": "Hello?"})(),
                ]
            ],
            run_id=run_id,
        )

        handler.on_llm_error(
            ConnectionError("API rate limit exceeded"),
            run_id=run_id,
        )

        tool_run = uuid4()
        handler.on_tool_start(
            {"name": "search", "description": "Web search"},
            '{"query": "python asyncio"}',
            run_id=tool_run,
        )
        handler.on_tool_error(
            TimeoutError("Tool timed out after 30s"),
            run_id=tool_run,
        )

    print(f"  Events emitted: {tracer.total_emitted}")
    print("  Both LLM error and tool error produced events with error details")
    print("  ✓ Error handling example complete")


# ---------------------------------------------------------------------------
# Example 4: TracedAgent wrapper
# ---------------------------------------------------------------------------


async def example_traced_agent(tracer: Tracer) -> None:
    """Show TracedAgent wrapping an existing agent object."""
    print("\n" + "=" * 68)
    print("EXAMPLE 4: TracedAgent Wrapper")
    print("=" * 68)

    class ResearchAgent:
        """Any existing agent — no changes required."""

        async def ainvoke(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
            await asyncio.sleep(0)  # simulate async work
            return {"output": f"Research result for: {inputs.get('input', '')}"}

    raw_agent = ResearchAgent()
    traced = TracedAgent(
        raw_agent,
        agent_id="research-agent",
        tenant_id="acme-corp",
        tracer=tracer,
    )

    async with async_new_trace(agent_id="research-agent", tenant_id="acme-corp"):
        result = await traced.arun("What caused the 2008 financial crisis?")

    print(f"  Result: {result}")
    print(f"  Events emitted: {tracer.total_emitted}")
    print("  ✓ TracedAgent wrapper example complete")


# ---------------------------------------------------------------------------
# Example 5: Wire callback handler into a real LangChain chain (if installed)
# ---------------------------------------------------------------------------


async def example_real_langchain(tracer: Tracer) -> None:
    """Show how to wire the handler into a real LangChain chain."""
    if not _LC_REAL:
        print("\n[Skipped] langchain-core not installed — skipping real chain example")
        return

    print("\n" + "=" * 68)
    print("EXAMPLE 5: Real LangChain Chain Wiring")
    print("=" * 68)

    from langchain_core.language_models.fake import FakeListLLM  # type: ignore[import]
    from langchain_core.prompts import ChatPromptTemplate  # type: ignore[import]

    handler = CausalityCallbackHandler(tracer=tracer)
    llm = FakeListLLM(responses=["The capital of France is Paris."])
    prompt = ChatPromptTemplate.from_template("What is the capital of {country}?")
    chain = prompt | llm

    async with async_new_trace(agent_id="chain-agent", tenant_id="acme-corp"):
        result = await chain.ainvoke(
            {"country": "France"},
            config={"callbacks": [handler]},
        )

    print(f"  Response: {result}")
    print(f"  Events emitted: {tracer.total_emitted}")
    print("  ✓ Real LangChain chain example complete")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main() -> None:
    print("=" * 68)
    print("ReplayOS + LangChain Integration Examples")
    print("=" * 68)

    tracer = await make_tracer()
    before = tracer.total_emitted

    try:
        await example_callback_handler(tracer)
        await example_retriever(tracer)
        await example_error_handling(tracer)
        await example_traced_agent(tracer)
        await example_real_langchain(tracer)
    finally:
        await tracer.stop()

    print("\n" + "=" * 68)
    print(f"Total events emitted across all examples: {tracer.total_emitted - before}")
    print("=" * 68)


if __name__ == "__main__":
    asyncio.run(main())
