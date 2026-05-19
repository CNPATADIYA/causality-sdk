"""TracedAgent wrapper for zero-change agent instrumentation."""

import asyncio
import logging
from typing import Any, Optional
from uuid import UUID

from causality_sdk.core.context import new_trace
from causality_sdk.core.tracer import Tracer, get_tracer

logger = logging.getLogger(__name__)


class TracedAgent:
    """Drop-in wrapper for automatic agent instrumentation.

    Usage:
        agent = TracedAgent(
            my_agent,
            agent_id="bot-v1",
            tenant_id="acme",
        )
        result = agent.run("What is the capital of France?")
    """

    def __init__(
        self,
        wrapped_agent: Any,
        agent_id: str,
        tenant_id: str,
        tracer: Optional[Tracer] = None,
        session_id: Optional[UUID] = None,
        source_framework: Optional[str] = None,
    ):
        """Initialize traced agent wrapper.

        Args:
            wrapped_agent: Agent to wrap
            agent_id: Unique agent identifier
            tenant_id: Tenant/organization ID
            tracer: Tracer instance (default: global tracer)
            session_id: Session ID (default: new UUID)
            source_framework: Framework name (optional)
        """
        self.wrapped_agent = wrapped_agent
        self.agent_id = agent_id
        self.tenant_id = tenant_id
        self.tracer = tracer or get_tracer()
        self.session_id = session_id
        self.source_framework = source_framework
        self._trace_context = None

    def run(self, query: str, **kwargs) -> Any:
        """Run agent with tracing (sync).

        Args:
            query: User input query
            **kwargs: Additional arguments to pass to agent

        Returns:
            Agent execution result
        """
        with new_trace(
            agent_id=self.agent_id,
            tenant_id=self.tenant_id,
            session_id=self.session_id,
            source_framework=self.source_framework,
        ) as ctx:
            self._trace_context = ctx

            # Emit initial prompt
            try:
                asyncio.create_task(
                    self.tracer.emit_prompt(
                        user_message=query,
                        model_name=self.agent_id,
                    )
                )
            except Exception as e:
                logger.debug("Error emitting initial prompt: %s", str(e))

            # Run agent
            if hasattr(self.wrapped_agent, "run"):
                result = self.wrapped_agent.run(query, **kwargs)
            elif hasattr(self.wrapped_agent, "invoke"):
                result = self.wrapped_agent.invoke({"input": query})
            elif callable(self.wrapped_agent):
                result = self.wrapped_agent(query, **kwargs)
            else:
                raise ValueError(f"Cannot determine how to run agent: {type(self.wrapped_agent)}")

            # Emit final response
            try:
                asyncio.create_task(
                    self.tracer.emit_model_response(
                        response_text=str(result),
                        model_name=self.agent_id,
                        latency_ms=0,
                    )
                )
            except Exception as e:
                logger.debug("Error emitting final response: %s", str(e))

            return result

    async def arun(self, query: str, **kwargs) -> Any:
        """Run agent with tracing (async).

        Args:
            query: User input query
            **kwargs: Additional arguments to pass to agent

        Returns:
            Agent execution result
        """
        from causality_sdk.core.context import async_new_trace

        async with async_new_trace(
            agent_id=self.agent_id,
            tenant_id=self.tenant_id,
            session_id=self.session_id,
            source_framework=self.source_framework,
        ) as ctx:
            self._trace_context = ctx

            await self.tracer.emit_prompt(
                user_message=query,
                model_name=self.agent_id,
            )

            # Run agent
            if hasattr(self.wrapped_agent, "arun"):
                result = await self.wrapped_agent.arun(query, **kwargs)
            elif hasattr(self.wrapped_agent, "ainvoke"):
                result = await self.wrapped_agent.ainvoke({"input": query})
            elif asyncio.iscoroutinefunction(self.wrapped_agent):
                result = await self.wrapped_agent(query, **kwargs)
            elif hasattr(self.wrapped_agent, "run"):
                result = await asyncio.to_thread(self.wrapped_agent.run, query)
            else:
                raise ValueError(f"Cannot determine how to run agent: {type(self.wrapped_agent)}")

            await self.tracer.emit_model_response(
                response_text=str(result),
                model_name=self.agent_id,
                latency_ms=0,
            )

            return result

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        pass

    async def __aenter__(self):
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        pass
