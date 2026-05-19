"""Tests for trace context management (context.py).

Covers:
- new_trace / async_new_trace: creation, isolation, reset
- new_span / async_new_span: child spans inherit trace_id
- Sequence number thread-safety
- Header round-trip (ReplayOS + W3C traceparent)
- Baggage propagation
- Concurrent traces are isolated via contextvars
- Thread-local fallback
"""

import asyncio
import threading
from uuid import UUID, uuid4

import pytest

from causality_sdk.core.context import (
    async_new_span,
    async_new_trace,
    clear_thread_context,
    context_from_headers,
    context_to_headers,
    current_context,
    get_or_raise,
    new_span,
    new_trace,
    set_thread_context,
)
from causality_sdk.core.context import TraceContext

# ---------------------------------------------------------------------------
# new_trace / async_new_trace
# ---------------------------------------------------------------------------


class TestNewTrace:
    def test_creates_trace_context(self):
        assert current_context() is None
        with new_trace(agent_id="a1", tenant_id="t1") as ctx:
            assert ctx is not None
            assert isinstance(ctx.trace_id, UUID)
            assert isinstance(ctx.span_id, UUID)
            assert ctx.agent_id == "a1"
            assert ctx.tenant_id == "t1"
            assert ctx.parent_span_id is None
        assert current_context() is None

    def test_current_context_inside(self):
        with new_trace(agent_id="a", tenant_id="t") as ctx:
            assert current_context() is ctx

    def test_context_reset_after_exit(self):
        with new_trace(agent_id="a", tenant_id="t"):
            pass
        assert current_context() is None

    def test_unique_ids_per_trace(self):
        ids = []
        for _ in range(5):
            with new_trace(agent_id="a", tenant_id="t") as ctx:
                ids.append((ctx.trace_id, ctx.span_id))
        trace_ids = {t for t, _ in ids}
        assert len(trace_ids) == 5  # all unique

    def test_session_id_auto_generated(self):
        with new_trace(agent_id="a", tenant_id="t") as ctx:
            assert ctx.session_id is not None

    def test_custom_session_id(self):
        sid = uuid4()
        with new_trace(agent_id="a", tenant_id="t", session_id=sid) as ctx:
            assert ctx.session_id == sid

    def test_baggage_propagated(self):
        with new_trace(agent_id="a", tenant_id="t", baggage={"env": "prod"}) as ctx:
            assert ctx.baggage == {"env": "prod"}

    def test_nested_traces_are_independent(self):
        with new_trace(agent_id="outer", tenant_id="t") as outer_ctx:
            outer_tid = outer_ctx.trace_id
            with new_trace(agent_id="inner", tenant_id="t") as inner_ctx:
                assert inner_ctx.trace_id != outer_tid
                assert current_context() is inner_ctx
            assert current_context() is outer_ctx

    def test_exception_restores_context(self):
        try:
            with new_trace(agent_id="a", tenant_id="t"):
                raise ValueError("boom")
        except ValueError:
            pass
        assert current_context() is None

    def test_get_or_raise_with_context(self):
        with new_trace(agent_id="a", tenant_id="t") as ctx:
            assert get_or_raise() is ctx

    def test_get_or_raise_without_context(self):
        with pytest.raises(ValueError, match="No active trace context"):
            get_or_raise()


class TestAsyncNewTrace:
    async def test_async_trace_context(self):
        assert current_context() is None
        async with async_new_trace(agent_id="a", tenant_id="t") as ctx:
            assert current_context() is ctx
            assert ctx.agent_id == "a"
        assert current_context() is None

    async def test_async_trace_resets_on_exception(self):
        try:
            async with async_new_trace(agent_id="a", tenant_id="t"):
                raise RuntimeError("test")
        except RuntimeError:
            pass
        assert current_context() is None


# ---------------------------------------------------------------------------
# new_span / async_new_span
# ---------------------------------------------------------------------------


class TestNewSpan:
    def test_span_inherits_trace_id(self):
        with new_trace(agent_id="a", tenant_id="t") as trace_ctx:
            tid = trace_ctx.trace_id
            with new_span() as span_ctx:
                assert span_ctx.trace_id == tid
                assert span_ctx.span_id != trace_ctx.span_id
                assert span_ctx.parent_span_id == trace_ctx.span_id

    def test_span_outside_trace_raises(self):
        with pytest.raises(ValueError):
            with new_span():
                pass

    def test_span_inherits_agent_and_tenant(self):
        with new_trace(agent_id="agent-x", tenant_id="tenant-y"):
            with new_span() as span_ctx:
                assert span_ctx.agent_id == "agent-x"
                assert span_ctx.tenant_id == "tenant-y"

    def test_nested_spans(self):
        with new_trace(agent_id="a", tenant_id="t") as root:
            with new_span() as span1:
                assert span1.parent_span_id == root.span_id
                with new_span() as span2:
                    assert span2.parent_span_id == span1.span_id
                assert current_context() is span1
            assert current_context() is root

    def test_span_baggage_copied_from_parent(self):
        with new_trace(agent_id="a", tenant_id="t", baggage={"x": "1"}):
            with new_span() as span:
                assert span.baggage == {"x": "1"}

    def test_span_with_explicit_parent(self):
        with new_trace(agent_id="a", tenant_id="t") as root:
            with new_span(parent_context=root) as span:
                assert span.parent_span_id == root.span_id


class TestAsyncNewSpan:
    async def test_async_span(self):
        async with async_new_trace(agent_id="a", tenant_id="t") as root:
            async with async_new_span() as span:
                assert span.trace_id == root.trace_id
                assert span.parent_span_id == root.span_id

    async def test_async_span_outside_trace_raises(self):
        with pytest.raises(ValueError):
            async with async_new_span():
                pass


# ---------------------------------------------------------------------------
# Sequence numbers
# ---------------------------------------------------------------------------


class TestSequenceNumbers:
    def test_sequence_increments(self):
        with new_trace(agent_id="a", tenant_id="t") as ctx:
            assert ctx.next_sequence() == 0
            assert ctx.next_sequence() == 1
            assert ctx.next_sequence() == 2

    def test_sequence_resets_per_trace(self):
        with new_trace(agent_id="a", tenant_id="t") as ctx1:
            ctx1.next_sequence()
            ctx1.next_sequence()
        with new_trace(agent_id="a", tenant_id="t") as ctx2:
            assert ctx2.next_sequence() == 0

    def test_sequence_thread_safe(self):
        results = []
        with new_trace(agent_id="a", tenant_id="t") as ctx:

            def worker():
                for _ in range(100):
                    results.append(ctx.next_sequence())

            threads = [threading.Thread(target=worker) for _ in range(5)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        assert len(results) == 500
        assert len(set(results)) == 500  # all unique


# ---------------------------------------------------------------------------
# Header serialisation / deserialisation
# ---------------------------------------------------------------------------


class TestContextHeaders:
    def test_to_headers_returns_dict(self):
        with new_trace(agent_id="agent-1", tenant_id="t-1") as ctx:
            headers = context_to_headers(ctx)

        assert isinstance(headers, dict)
        assert "X-Trace-Id" in headers
        assert "X-Span-Id" in headers
        assert headers["X-Tenant-Id"] == "t-1"
        assert headers["X-Agent-Id"] == "agent-1"
        assert "traceparent" in headers

    def test_from_headers_round_trip(self):
        with new_trace(agent_id="ag", tenant_id="tn") as ctx:
            headers = context_to_headers(ctx)
            restored = context_from_headers(headers)

        assert restored is not None
        assert restored.trace_id == ctx.trace_id
        assert restored.agent_id == ctx.agent_id
        assert restored.tenant_id == ctx.tenant_id

    def test_from_invalid_headers_returns_none(self):
        result = context_from_headers({"X-Trace-Id": "not-a-uuid"})
        assert result is None

    def test_from_empty_headers_returns_none(self):
        result = context_from_headers({})
        assert result is None

    def test_w3c_traceparent_format(self):
        with new_trace(agent_id="a", tenant_id="t") as ctx:
            tp = ctx.w3c_traceparent

        parts = tp.split("-")
        assert parts[0] == "00"
        assert len(parts[1]) == 32  # 16-byte trace_id as hex
        assert len(parts[2]) == 16  # 8-byte span portion
        assert parts[3] == "01"

    def test_baggage_round_trip(self):
        with new_trace(agent_id="a", tenant_id="t", baggage={"env": "prod", "ver": "2"}) as ctx:
            headers = context_to_headers(ctx)
            restored = context_from_headers(headers)

        assert restored is not None
        assert restored.baggage.get("env") == "prod"
        assert restored.baggage.get("ver") == "2"

    def test_to_headers_uses_current_context_if_none_passed(self):
        with new_trace(agent_id="ag", tenant_id="tn"):
            headers = context_to_headers()  # no explicit ctx
        assert headers["X-Tenant-Id"] == "tn"

    def test_to_headers_outside_context_returns_empty(self):
        headers = context_to_headers()
        assert headers == {}


# ---------------------------------------------------------------------------
# Concurrent trace isolation
# ---------------------------------------------------------------------------


class TestConcurrentTraces:
    async def test_async_tasks_get_isolated_context(self):
        """contextvars are copied to child tasks — each task sees its own trace."""
        results: dict = {}

        async def work(name: str, sleep_s: float):
            async with async_new_trace(agent_id=name, tenant_id="t"):
                await asyncio.sleep(sleep_s)
                results[name] = current_context().trace_id

        await asyncio.gather(
            work("task-a", 0.02),
            work("task-b", 0.01),
        )

        assert results["task-a"] != results["task-b"]

    async def test_child_task_inherits_parent_context(self):
        """asyncio.create_task copies the current context snapshot."""
        captured = {}

        async with async_new_trace(agent_id="parent", tenant_id="t") as parent_ctx:

            async def child():
                captured["trace_id"] = current_context().trace_id

            task = asyncio.create_task(child())
            await task

        assert captured["trace_id"] == parent_ctx.trace_id

    async def test_many_concurrent_traces_all_unique(self):
        trace_ids = []

        async def one_trace(i: int):
            async with async_new_trace(agent_id=f"agent-{i}", tenant_id="t") as ctx:
                await asyncio.sleep(0)
                trace_ids.append(ctx.trace_id)

        await asyncio.gather(*(one_trace(i) for i in range(20)))

        assert len(trace_ids) == 20
        assert len(set(trace_ids)) == 20  # all unique


# ---------------------------------------------------------------------------
# Thread-local fallback
# ---------------------------------------------------------------------------


class TestThreadLocalContext:
    def test_set_and_get_thread_context(self):
        ctx = TraceContext(
            trace_id=uuid4(),
            span_id=uuid4(),
            parent_span_id=None,
            agent_id="a",
            session_id=uuid4(),
            tenant_id="t",
        )
        set_thread_context(ctx)
        assert current_context() is ctx
        clear_thread_context()
        assert current_context() is None

    def test_contextvar_takes_priority_over_thread_local(self):
        thread_ctx = TraceContext(
            trace_id=uuid4(),
            span_id=uuid4(),
            parent_span_id=None,
            agent_id="thread",
            session_id=uuid4(),
            tenant_id="t",
        )
        set_thread_context(thread_ctx)
        with new_trace(agent_id="contextvar", tenant_id="t") as cv_ctx:
            assert current_context() is cv_ctx  # contextvar wins
        clear_thread_context()

    def test_thread_local_visible_in_other_thread(self):
        ctx = TraceContext(
            trace_id=uuid4(),
            span_id=uuid4(),
            parent_span_id=None,
            agent_id="a",
            session_id=uuid4(),
            tenant_id="t",
        )
        set_thread_context(ctx)

        seen_in_thread: list = []

        def worker():
            # Thread-local is per-thread, so this thread won't see it
            seen_in_thread.append(current_context())

        t = threading.Thread(target=worker)
        t.start()
        t.join()

        assert seen_in_thread[0] is None  # different thread, no context
        clear_thread_context()
