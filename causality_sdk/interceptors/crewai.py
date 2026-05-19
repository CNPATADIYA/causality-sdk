"""CrewAI interceptor for event capture."""

import asyncio
import logging
import time
from functools import wraps

from causality_sdk.core.tracer import Tracer
from causality_sdk.interceptors.base import BaseInterceptor

logger = logging.getLogger(__name__)


class ReplayOSCrewAIInterceptor(BaseInterceptor):
    """CrewAI interceptor for task and tool execution tracing."""

    def __init__(self, tracer: Tracer):
        """Initialize CrewAI interceptor.

        Args:
            tracer: Tracer instance
        """
        super().__init__(tracer)
        self._original_task_execute = None
        self._original_tool_run = None

    def install(self) -> None:
        """Install CrewAI hooks."""
        try:
            from crewai import Task, BaseTool

            self._original_task_execute = Task._execute_core
            self._original_tool_run = BaseTool._run

            Task._execute_core = self._wrap_task_execute(self._original_task_execute)
            BaseTool._run = self._wrap_tool_run(self._original_tool_run)

            logger.info("CrewAI interceptor installed")
        except ImportError:
            logger.warning("CrewAI not installed, skipping installation")

    def uninstall(self) -> None:
        """Uninstall CrewAI hooks."""
        try:
            if self._original_task_execute:
                from crewai import Task, BaseTool

                Task._execute_core = self._original_task_execute
                BaseTool._run = self._original_tool_run
                logger.info("CrewAI interceptor uninstalled")
        except Exception as e:
            logger.error("Error uninstalling CrewAI interceptor: %s", str(e))

    def _wrap_task_execute(self, original):
        """Wrap Task._execute_core."""

        @wraps(original)
        def wrapped(self_inner, *args, **kwargs):
            start_time = time.time()
            try:
                result = original(self_inner, *args, **kwargs)
                latency_ms = (time.time() - start_time) * 1000
                try:
                    asyncio.create_task(
                        self.tracer.emit_action(
                            action_type="crewai_task_execution",
                            target=getattr(self_inner, "name", "unknown"),
                            parameters={},
                            duration_ms=latency_ms,
                            success=True,
                        )
                    )
                except Exception as e:
                    logger.debug("Error emitting CrewAI task event: %s", str(e))
                return result
            except Exception as e:
                latency_ms = (time.time() - start_time) * 1000
                try:
                    asyncio.create_task(
                        self.tracer.emit_action(
                            action_type="crewai_task_execution",
                            target=getattr(self_inner, "name", "unknown"),
                            parameters={},
                            duration_ms=latency_ms,
                            success=False,
                            error=str(e),
                        )
                    )
                except Exception as emit_error:
                    logger.debug("Error emitting CrewAI error event: %s", str(emit_error))
                raise

        return wrapped

    def _wrap_tool_run(self, original):
        """Wrap BaseTool._run."""

        @wraps(original)
        def wrapped(self_inner, *args, **kwargs):
            start_time = time.time()
            try:
                result = original(self_inner, *args, **kwargs)
                latency_ms = (time.time() - start_time) * 1000
                try:
                    asyncio.create_task(
                        self.tracer.emit_tool_call(
                            tool_name=getattr(self_inner, "name", "unknown"),
                            input_args={"args": args, "kwargs": kwargs},
                            output=str(result),
                            duration_ms=latency_ms,
                            success=True,
                        )
                    )
                except Exception as e:
                    logger.debug("Error emitting CrewAI tool event: %s", str(e))
                return result
            except Exception as e:
                latency_ms = (time.time() - start_time) * 1000
                try:
                    asyncio.create_task(
                        self.tracer.emit_tool_call(
                            tool_name=getattr(self_inner, "name", "unknown"),
                            input_args={"args": args, "kwargs": kwargs},
                            output=None,
                            duration_ms=latency_ms,
                            success=False,
                            error=str(e),
                        )
                    )
                except Exception as emit_error:
                    logger.debug("Error emitting CrewAI error event: %s", str(emit_error))
                raise

        return wrapped
