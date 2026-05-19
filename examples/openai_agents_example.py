"""OpenAI SDK and OpenAI Agents SDK integration examples for ReplayOS.

Demonstrates two interceptors:
  1. ReplayOSOpenAIInterceptor  — patches ChatCompletions (sync + async)
  2. ReplayOSAgentsHooks        — hooks into openai-agents Runner lifecycle

Run with:
    OPENAI_API_KEY=sk-... python examples/openai_agents_example.py

All examples work WITHOUT real API keys — mock objects substitute the
actual OpenAI network calls.
"""

import asyncio
import logging
import os
from typing import AsyncIterator, Iterator
from uuid import uuid4

from causality_sdk.core.context import async_new_trace
from causality_sdk.core.tracer import Tracer, TracerConfig
from causality_sdk.interceptors.openai import (
    ReplayOSAgentsHooks,
    ReplayOSOpenAIInterceptor,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tracer setup — one shared instance
# ---------------------------------------------------------------------------


async def make_tracer() -> Tracer:
    config = TracerConfig(
        agent_id="openai-demo-agent",
        tenant_id="acme-corp",
        api_url=os.getenv("REPLAY_API_URL", "http://localhost:8000"),
        api_key=os.getenv("REPLAY_API_KEY", "dev-key"),
    )
    tracer = Tracer(config)
    await tracer.start()
    return tracer


# ---------------------------------------------------------------------------
# Mock openai objects (no real network calls needed)
# ---------------------------------------------------------------------------


class _MockUsage:
    prompt_tokens = 15
    completion_tokens = 30
    total_tokens = 45


class _MockChoice:
    def __init__(self, content: str, finish_reason: str = "stop") -> None:
        self.message = type("msg", (), {"content": content, "role": "assistant"})()
        self.finish_reason = finish_reason


class _MockResponse:
    def __init__(self, content: str, model: str = "gpt-4o") -> None:
        self.choices = [_MockChoice(content)]
        self.model = model
        self.usage = _MockUsage()
        self.id = f"chatcmpl-{uuid4().hex[:8]}"


class _MockChunk:
    def __init__(self, token: str) -> None:
        self.choices = [type("c", (), {"delta": type("d", (), {"content": token})()})()]


class _MockStreamingResponse:
    """Mimics openai.Stream[ChatCompletionChunk]."""

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens

    def __iter__(self) -> Iterator[_MockChunk]:
        for token in self._tokens:
            yield _MockChunk(token)


class _AsyncMockStreamingResponse:
    """Mimics openai.AsyncStream[ChatCompletionChunk]."""

    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens

    def __aiter__(self) -> AsyncIterator[_MockChunk]:
        return self._aiter()

    async def _aiter(self) -> AsyncIterator[_MockChunk]:
        for token in self._tokens:
            await asyncio.sleep(0)
            yield _MockChunk(token)


# ---------------------------------------------------------------------------
# Example 1: Sync ChatCompletion with interceptor
# ---------------------------------------------------------------------------


async def example_sync_chat(tracer: Tracer) -> None:
    """Interceptor wraps sync Completions.create and emits prompt + response."""
    print("\n" + "=" * 68)
    print("EXAMPLE 1: Sync ChatCompletion (mocked)")
    print("=" * 68)

    interceptor = ReplayOSOpenAIInterceptor(tracer=tracer)

    # Inject a mock so we don't need a real API key
    class _FakeCompletions:
        def create(self_inner, *args, **kwargs):
            return _MockResponse("The speed of light is ~3×10⁸ m/s.")

    fake = _FakeCompletions()

    # Wrap the fake method the same way the interceptor wraps the real one
    original = fake.create
    fake.create = interceptor._wrap_sync(original).__get__(fake, type(fake))

    async with async_new_trace(agent_id="sync-agent", tenant_id="acme-corp"):
        response = fake.create(
            messages=[
                {"role": "system", "content": "You are a physics tutor."},
                {"role": "user", "content": "What is the speed of light?"},
            ],
            model="gpt-4o",
            temperature=0.2,
        )

    print(f"  Response: {response.choices[0].message.content}")
    print(f"  Events emitted: {tracer.total_emitted}")
    print("  ✓ Sync interceptor example complete")


# ---------------------------------------------------------------------------
# Example 2: Async ChatCompletion with interceptor
# ---------------------------------------------------------------------------


async def example_async_chat(tracer: Tracer) -> None:
    """Interceptor wraps async AsyncCompletions.create."""
    print("\n" + "=" * 68)
    print("EXAMPLE 2: Async ChatCompletion (mocked)")
    print("=" * 68)

    interceptor = ReplayOSOpenAIInterceptor(tracer=tracer)

    class _FakeAsyncCompletions:
        async def create(self_inner, *args, **kwargs):
            await asyncio.sleep(0)
            return _MockResponse("Machine learning uses statistical patterns to make predictions.")

    fake = _FakeAsyncCompletions()
    original = fake.create
    fake.create = interceptor._wrap_async(original).__get__(fake, type(fake))

    async with async_new_trace(agent_id="async-agent", tenant_id="acme-corp"):
        response = await fake.create(
            messages=[{"role": "user", "content": "Explain machine learning briefly."}],
            model="gpt-4o",
            temperature=0.7,
            max_tokens=256,
        )

    print(f"  Response: {response.choices[0].message.content}")
    print(f"  Events emitted: {tracer.total_emitted}")
    print("  ✓ Async interceptor example complete")


# ---------------------------------------------------------------------------
# Example 3: Streaming response (sync)
# ---------------------------------------------------------------------------


async def example_streaming_sync(tracer: Tracer) -> None:
    """Streaming tokens are accumulated; full response emitted on stream exhaustion."""
    print("\n" + "=" * 68)
    print("EXAMPLE 3: Streaming ChatCompletion (sync, mocked)")
    print("=" * 68)

    interceptor = ReplayOSOpenAIInterceptor(tracer=tracer)
    tokens = ["Async", " programming", " improves", " I/O", " throughput", "."]

    class _FakeCompletions:
        def create(self_inner, *args, **kwargs):
            return _MockStreamingResponse(tokens)

    fake = _FakeCompletions()
    original = fake.create
    fake.create = interceptor._wrap_sync(original).__get__(fake, type(fake))

    async with async_new_trace(agent_id="stream-agent", tenant_id="acme-corp"):
        stream = fake.create(
            messages=[{"role": "user", "content": "What does async help with?"}],
            model="gpt-4o",
            stream=True,
        )
        collected = []
        for chunk in stream:
            if chunk.choices:
                delta = chunk.choices[0].delta
                if delta.content:
                    collected.append(delta.content)

    print(f"  Streamed: {''.join(collected)}")
    print(f"  Events emitted: {tracer.total_emitted}")
    print("  ✓ Streaming sync example complete")


# ---------------------------------------------------------------------------
# Example 4: Streaming response (async)
# ---------------------------------------------------------------------------


async def example_streaming_async(tracer: Tracer) -> None:
    """Async streaming — chunks are accumulated and full text emitted at end."""
    print("\n" + "=" * 68)
    print("EXAMPLE 4: Streaming ChatCompletion (async, mocked)")
    print("=" * 68)

    interceptor = ReplayOSOpenAIInterceptor(tracer=tracer)
    tokens = ["Python", " is", " great", " for", " data", " science", "."]

    class _FakeAsyncCompletions:
        async def create(self_inner, *args, **kwargs):
            return _AsyncMockStreamingResponse(tokens)

    fake = _FakeAsyncCompletions()
    original = fake.create
    fake.create = interceptor._wrap_async(original).__get__(fake, type(fake))

    async with async_new_trace(agent_id="async-stream-agent", tenant_id="acme-corp"):
        stream = await fake.create(
            messages=[{"role": "user", "content": "Python in one sentence?"}],
            model="gpt-4o",
            stream=True,
        )
        collected = []
        async for chunk in stream:
            if chunk.choices:
                delta = chunk.choices[0].delta
                if delta.content:
                    collected.append(delta.content)

    print(f"  Streamed: {''.join(collected)}")
    print(f"  Events emitted: {tracer.total_emitted}")
    print("  ✓ Streaming async example complete")


# ---------------------------------------------------------------------------
# Example 5: Error handling
# ---------------------------------------------------------------------------


async def example_error_handling(tracer: Tracer) -> None:
    """Interceptor still emits a model response event when the API call fails."""
    print("\n" + "=" * 68)
    print("EXAMPLE 5: Error Handling")
    print("=" * 68)

    interceptor = ReplayOSOpenAIInterceptor(tracer=tracer)

    class _FailingCompletions:
        def create(self_inner, *args, **kwargs):
            raise ConnectionError("API rate limit exceeded (429)")

    fake = _FailingCompletions()
    original = fake.create
    fake.create = interceptor._wrap_sync(original).__get__(fake, type(fake))

    async with async_new_trace(agent_id="error-agent", tenant_id="acme-corp"):
        try:
            fake.create(
                messages=[{"role": "user", "content": "Hello?"}],
                model="gpt-4o",
            )
        except ConnectionError as exc:
            print(f"  Caught expected error: {exc}")

    print(f"  Events emitted: {tracer.total_emitted} (includes error-flagged response)")
    print("  ✓ Error handling example complete")


# ---------------------------------------------------------------------------
# Example 6: OpenAI Agents SDK hooks
# ---------------------------------------------------------------------------


async def example_agents_sdk_hooks(tracer: Tracer) -> None:
    """Simulate openai-agents SDK lifecycle events through ReplayOSAgentsHooks."""
    print("\n" + "=" * 68)
    print("EXAMPLE 6: OpenAI Agents SDK Hooks (mocked lifecycle)")
    print("=" * 68)

    hooks = ReplayOSAgentsHooks(tracer=tracer)

    # Minimal agent and context stubs
    class _Agent:
        def __init__(self, name: str, model: str = "gpt-4o") -> None:
            self.name = name
            self.model = model
            self.instructions = "You are a research assistant."

    class _Tool:
        def __init__(self, name: str) -> None:
            self.name = name

    class _Context:
        pass

    agent = _Agent("ResearchAgent")
    sub_agent = _Agent("SummaryAgent")
    search_tool = _Tool("web_search")
    ctx = _Context()

    async with async_new_trace(agent_id="agents-sdk-demo", tenant_id="acme-corp"):
        # Simulate full agent lifecycle
        await hooks.on_agent_start(ctx, agent)
        await hooks.on_tool_start(ctx, agent, search_tool)
        await asyncio.sleep(0.01)  # tool execution
        await hooks.on_tool_end(ctx, agent, search_tool, "Found 10 results about AI.")
        await hooks.on_handoff(ctx, agent, sub_agent)
        await hooks.on_agent_start(ctx, sub_agent)
        await hooks.on_agent_end(ctx, sub_agent, "Summary: AI is advancing rapidly.")
        await hooks.on_agent_end(ctx, agent, "Research complete.")

    print(f"  Events emitted: {tracer.total_emitted}")
    print("  Captured: agent_start → tool_start → tool_end → handoff → agent_end")
    print("  ✓ Agents SDK hooks example complete")


# ---------------------------------------------------------------------------
# Example 7: Real openai + interceptor (requires OPENAI_API_KEY)
# ---------------------------------------------------------------------------


async def example_real_openai(tracer: Tracer) -> None:
    """Demonstrate with the real openai SDK if OPENAI_API_KEY is set."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("\n[Skipped] OPENAI_API_KEY not set — skipping real OpenAI example")
        return

    print("\n" + "=" * 68)
    print("EXAMPLE 7: Real OpenAI API Call")
    print("=" * 68)

    try:
        from openai import AsyncOpenAI  # type: ignore[import]
    except ImportError:
        print("[Skipped] openai package not installed")
        return

    interceptor = ReplayOSOpenAIInterceptor(tracer=tracer)
    interceptor.install()

    client = AsyncOpenAI(api_key=api_key)

    async with async_new_trace(agent_id="real-openai-agent", tenant_id="acme-corp"):
        response = await client.chat.completions.create(
            messages=[{"role": "user", "content": "Say hello in one word."}],
            model="gpt-4o-mini",
            max_tokens=10,
        )
        print(f"  Response: {response.choices[0].message.content}")

    interceptor.uninstall()
    print(f"  Events emitted: {tracer.total_emitted}")
    print("  ✓ Real OpenAI example complete")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main() -> None:
    print("=" * 68)
    print("ReplayOS + OpenAI Integration Examples")
    print("=" * 68)

    tracer = await make_tracer()

    try:
        await example_sync_chat(tracer)
        await example_async_chat(tracer)
        await example_streaming_sync(tracer)
        await example_streaming_async(tracer)
        await example_error_handling(tracer)
        await example_agents_sdk_hooks(tracer)
        await example_real_openai(tracer)
    finally:
        await tracer.stop()

    print("\n" + "=" * 68)
    print(f"Total events emitted: {tracer.total_emitted}")
    print("=" * 68)


if __name__ == "__main__":
    asyncio.run(main())
