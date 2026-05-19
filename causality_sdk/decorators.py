"""Instrumentation decorators for simple event tracing."""

import asyncio
import functools
import logging
import time
from typing import Callable, Optional

from causality_sdk.core.tracer import Tracer, get_tracer

logger = logging.getLogger(__name__)


def trace_tool(
    tool_name: Optional[str] = None,
    description: Optional[str] = None,
    tracer: Optional[Tracer] = None,
) -> Callable:
    """Decorator to trace tool/function calls.

    Usage:
        @trace_tool(tool_name="send_email")
        def send_email(to, subject, body):
            ...

        @trace_tool()  # Uses function name
        async def fetch_data(url):
            ...

    Args:
        tool_name: Tool name (default: function name)
        description: Tool description (optional)
        tracer: Tracer instance (default: global tracer)

    Returns:
        Decorated function
    """
    if tracer is None:
        tracer = get_tracer()

    def decorator(func: Callable) -> Callable:
        name = tool_name or func.__name__
        is_async = asyncio.iscoroutinefunction(func)

        if is_async:

            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                start_time = time.time()
                try:
                    result = await func(*args, **kwargs)
                    duration_ms = (time.time() - start_time) * 1000
                    await tracer.emit_tool_call(
                        tool_name=name,
                        input_args={"args": args, "kwargs": kwargs},
                        output=result,
                        duration_ms=duration_ms,
                        success=True,
                    )
                    return result
                except Exception as e:
                    duration_ms = (time.time() - start_time) * 1000
                    await tracer.emit_tool_call(
                        tool_name=name,
                        input_args={"args": args, "kwargs": kwargs},
                        output=None,
                        duration_ms=duration_ms,
                        success=False,
                        error=str(e),
                        error_type=type(e).__name__,
                    )
                    raise

            return async_wrapper
        else:

            @functools.wraps(func)
            def sync_wrapper(*args, **kwargs):
                start_time = time.time()
                try:
                    result = func(*args, **kwargs)
                    duration_ms = (time.time() - start_time) * 1000
                    try:
                        asyncio.create_task(
                            tracer.emit_tool_call(
                                tool_name=name,
                                input_args={"args": args, "kwargs": kwargs},
                                output=result,
                                duration_ms=duration_ms,
                                success=True,
                            )
                        )
                    except Exception as emit_error:
                        logger.debug("Error emitting tool event: %s", str(emit_error))
                    return result
                except Exception as e:
                    duration_ms = (time.time() - start_time) * 1000
                    try:
                        asyncio.create_task(
                            tracer.emit_tool_call(
                                tool_name=name,
                                input_args={"args": args, "kwargs": kwargs},
                                output=None,
                                duration_ms=duration_ms,
                                success=False,
                                error=str(e),
                                error_type=type(e).__name__,
                            )
                        )
                    except Exception as emit_error:
                        logger.debug("Error emitting error event: %s", str(emit_error))
                    raise

            return sync_wrapper

    return decorator


def trace_agent_action(
    action_type: str,
    target: str = "",
    irreversible: bool = False,
    tracer: Optional[Tracer] = None,
) -> Callable:
    """Decorator to trace agent actions.

    Usage:
        @trace_agent_action(action_type="send_email", target="user@example.com")
        def send_email(to, subject, body):
            ...

    Args:
        action_type: Type of action (send_email, deploy, modify_db, etc.)
        target: Target of action (email address, service name, etc.)
        irreversible: Whether action cannot be undone (default: False)
        tracer: Tracer instance (default: global tracer)

    Returns:
        Decorated function
    """
    if tracer is None:
        tracer = get_tracer()

    def decorator(func: Callable) -> Callable:
        is_async = asyncio.iscoroutinefunction(func)

        if is_async:

            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                start_time = time.time()
                try:
                    result = await func(*args, **kwargs)
                    duration_ms = (time.time() - start_time) * 1000
                    await tracer.emit_action(
                        action_type=action_type,
                        target=target,
                        parameters={"args": args, "kwargs": kwargs},
                        duration_ms=duration_ms,
                        success=True,
                        irreversible=irreversible,
                    )
                    return result
                except Exception as e:
                    duration_ms = (time.time() - start_time) * 1000
                    await tracer.emit_action(
                        action_type=action_type,
                        target=target,
                        parameters={"args": args, "kwargs": kwargs},
                        duration_ms=duration_ms,
                        success=False,
                        error=str(e),
                        irreversible=irreversible,
                    )
                    raise

            return async_wrapper
        else:

            @functools.wraps(func)
            def sync_wrapper(*args, **kwargs):
                start_time = time.time()
                try:
                    result = func(*args, **kwargs)
                    duration_ms = (time.time() - start_time) * 1000
                    try:
                        asyncio.create_task(
                            tracer.emit_action(
                                action_type=action_type,
                                target=target,
                                parameters={"args": args, "kwargs": kwargs},
                                duration_ms=duration_ms,
                                success=True,
                                irreversible=irreversible,
                            )
                        )
                    except Exception as emit_error:
                        logger.debug("Error emitting action event: %s", str(emit_error))
                    return result
                except Exception as e:
                    duration_ms = (time.time() - start_time) * 1000
                    try:
                        asyncio.create_task(
                            tracer.emit_action(
                                action_type=action_type,
                                target=target,
                                parameters={"args": args, "kwargs": kwargs},
                                duration_ms=duration_ms,
                                success=False,
                                error=str(e),
                                irreversible=irreversible,
                            )
                        )
                    except Exception as emit_error:
                        logger.debug("Error emitting error event: %s", str(emit_error))
                    raise

            return sync_wrapper

    return decorator


def trace_llm_call(
    model_name: str,
    tracer: Optional[Tracer] = None,
) -> Callable:
    """Decorator to trace LLM calls.

    Expects function to return (response_text, tokens_dict) tuple.

    Usage:
        @trace_llm_call(model_name="gpt-4")
        def call_llm(prompt):
            response = openai.ChatCompletion.create(...)
            return response.choices[0].message.content, response.usage

    Args:
        model_name: LLM model name
        tracer: Tracer instance (default: global tracer)

    Returns:
        Decorated function
    """
    if tracer is None:
        tracer = get_tracer()

    def decorator(func: Callable) -> Callable:
        is_async = asyncio.iscoroutinefunction(func)

        if is_async:

            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                start_time = time.time()
                try:
                    response_text, tokens = await func(*args, **kwargs)
                    latency_ms = (time.time() - start_time) * 1000
                    await tracer.emit_model_response(
                        response_text=response_text,
                        model_name=model_name,
                        latency_ms=latency_ms,
                        tokens_used=tokens,
                    )
                    return response_text, tokens
                except Exception as e:
                    latency_ms = (time.time() - start_time) * 1000
                    logger.debug("LLM call error: %s", str(e))
                    raise

            return async_wrapper
        else:

            @functools.wraps(func)
            def sync_wrapper(*args, **kwargs):
                start_time = time.time()
                try:
                    response_text, tokens = func(*args, **kwargs)
                    latency_ms = (time.time() - start_time) * 1000
                    try:
                        asyncio.create_task(
                            tracer.emit_model_response(
                                response_text=response_text,
                                model_name=model_name,
                                latency_ms=latency_ms,
                                tokens_used=tokens,
                            )
                        )
                    except Exception as emit_error:
                        logger.debug("Error emitting LLM event: %s", str(emit_error))
                    return response_text, tokens
                except Exception as e:
                    logger.debug("LLM call error: %s", str(e))
                    raise

            return sync_wrapper

    return decorator
