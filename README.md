# ReplayOS Causality SDK

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![PyPI](https://img.shields.io/pypi/v/causality-sdk?label=pypi)](https://pypi.org/project/causality-sdk/)
[![CI](https://github.com/replayos/causality-sdk/actions/workflows/ci.yml/badge.svg)](https://github.com/replayos/causality-sdk/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

> Zero-change instrumentation for AI agents. Capture complete causality graphs for replaying and debugging decisions.

This is the **standalone open-source repository** for `causality-sdk` (Apache-2.0). The full ReplayOS platform monorepo ships a nested copy under `sdk/`; see [SYNC_WITH_MONOREPO.md](SYNC_WITH_MONOREPO.md) for how to keep them aligned.

The ReplayOS Causality SDK provides production-ready event capture for AI agent execution across LangChain, CrewAI, OpenAI, and custom agents.

## Features

- **Zero-change instrumentation**: Drop in a callback handler or decorator—no agent code changes required
- **Complete causality capture**: Tracks prompts, tool calls, memory reads/writes, actions, and more
- **Async-native**: Built on Python asyncio for non-blocking event emission (< 1µs)
- **Offline-capable**: SQLite fallback storage when network is unavailable
- **Framework support**: LangChain, CrewAI, OpenAI Agents SDK, custom agents
- **Distributed tracing**: Automatic trace_id/span_id propagation across calls
- **Resilient transport**: HTTP primary + optional Kafka fallback with retry logic

## Installation

```bash
pip install causality-sdk

# With framework support
pip install causality-sdk[langchain,openai,crewai]

# With Kafka transport
pip install causality-sdk[kafka]

# Development
pip install causality-sdk[dev]
```

## Quick Start

### 1. Configure the Global Tracer

```python
from causality_sdk import configure, Tracer, TracerConfig

config = TracerConfig(
    agent_id="customer-service-bot-v1",
    tenant_id="acme-corp",
    api_url="http://localhost:8000",
    source_framework="langchain",
)

tracer = configure(config)
```

### 2. LangChain Integration (Callback Handler)

```python
from causality_sdk.interceptors.langchain import get_langchain_handler
from langchain.agents import AgentExecutor, create_react_agent

tracer = get_tracer()
handler = get_langchain_handler(tracer)

agent = create_react_agent(...)
executor = AgentExecutor.from_agent_and_tools(
    agent=agent,
    tools=tools,
    callbacks=[handler],  # Add callback
)

with new_trace(agent_id="bot", tenant_id="acme"):
    result = executor.invoke({"input": "What is the weather?"})
```

### 3. Decorator Pattern (Custom Agents)

```python
from causality_sdk import trace_tool, trace_agent_action, new_trace

@trace_tool(tool_name="fetch_weather")
def get_weather(location: str) -> dict:
    # Tool implementation
    return {"temp": 72, "condition": "sunny"}

@trace_agent_action(action_type="send_notification", target="user@example.com")
def send_notification(message: str) -> bool:
    # Action implementation
    return True

with new_trace(agent_id="bot", tenant_id="acme"):
    weather = get_weather("NYC")
    send_notification(f"Weather: {weather['condition']}")
```

### 4. TracedAgent Wrapper

```python
from causality_sdk import TracedAgent

agent = TracedAgent(
    my_custom_agent,
    agent_id="bot-v1",
    tenant_id="acme",
)

result = agent.run("What should I do next?")
```

## Architecture

```
┌─────────────────────────────────────────┐
│  Agent Code (LangChain/CrewAI/Custom)   │
└─────────────────────────────────────────┘
                 │
         ┌───────┼───────┐
         ▼       ▼       ▼
    Callback  Decorator  Wrapper
    Handler              TracedAgent
         │       │       │
         └───────┴───────┘
                 │
                 ▼
      ┌────────────────────┐
      │  core/tracer.py    │ ← Main emit engine
      │  creates events    │
      └────────────────────┘
                 │
                 ▼
      ┌────────────────────┐
      │  core/context.py   │ ← ContextVar propagation
      │  (trace_id, seq#)  │
      └────────────────────┘
                 │
                 ▼
      ┌────────────────────┐
      │  core/buffer.py    │ ← Async queue, batch flush
      │  < 1µs per event   │
      └────────────────────┘
                 │
         ┌───────┴────────┐
         ▼                ▼
    HTTP Transport   SQLite Fallback
    (primary)         (offline)
         │                │
         └────────┬───────┘
                  ▼
         ReplayOS Backend
         (Redpanda/ClickHouse/Neo4j)
```

## Configuration

### Environment Variables

```bash
export REPLAY_API_URL="http://localhost:8000"
export REPLAY_API_KEY="sk_test_xxxxx"
export REPLAY_AGENT_ID="customer-service-bot"
export REPLAY_TENANT_ID="acme-corp"
export REPLAY_SOURCE_FRAMEWORK="langchain"
export REPLAY_LOCAL_DB_PATH="~/.replayos/events.db"
```

### Programmatic Configuration

```python
from causality_sdk import TracerConfig, configure

config = TracerConfig(
    agent_id="my-agent",
    tenant_id="my-org",
    api_url="http://localhost:8000",  # API endpoint
    api_key="sk_test_...",              # Optional API key
    kafka_bootstrap="localhost:9092",   # Optional Kafka fallback
    buffer_config=BufferConfig(
        max_size=10_000,
        flush_interval_ms=500,
        batch_size=100,
    ),
    enable_local_storage=True,
    local_db_path="~/.replayos/events.db",
    source_framework="langchain",
)

tracer = configure(config)
```

## Context Management

### Sync Traces

```python
from causality_sdk import new_trace

with new_trace(
    agent_id="bot",
    tenant_id="acme",
    session_id=None,  # Auto-generated if omitted
) as ctx:
    # All events in this block share the same trace_id
    tracer.emit_prompt(user_message="Hello")
    tracer.emit_model_response(response_text="Hi there!", model_name="gpt-4", latency_ms=150)
```

### Async Traces

```python
from causality_sdk import async_new_trace

async with async_new_trace(agent_id="bot", tenant_id="acme"):
    await tracer.emit_prompt(user_message="Hello")
    await tracer.emit_model_response(...)
```

### Nested Spans

```python
from causality_sdk import new_trace, new_span

with new_trace(agent_id="bot", tenant_id="acme"):
    parent_context = current_context()
    
    # Nested span — same trace_id, new span_id
    with new_span(parent_context):
        tracer.emit_tool_call(
            tool_name="search_docs",
            input_args={"query": "..."},
            output="...",
            duration_ms=100,
        )
```

## Event Types

### PromptEvent
Emitted when a prompt is sent to an LLM.

```python
await tracer.emit_prompt(
    user_message="What is the capital of France?",
    model_name="gpt-4",
    system_prompt="You are a helpful assistant.",
    temperature=0.7,
)
```

### ModelResponseEvent
Emitted when an LLM returns a response.

```python
await tracer.emit_model_response(
    response_text="The capital of France is Paris.",
    model_name="gpt-4",
    latency_ms=1234.5,
)
```

### ToolCallEvent
Emitted when a tool/function is called.

```python
await tracer.emit_tool_call(
    tool_name="search_wikipedia",
    input_args={"query": "France"},
    output="...",
    duration_ms=567,
    success=True,
)
```

### ActionEvent
Emitted when the agent takes an action (send email, deploy, modify DB, etc.).

```python
await tracer.emit_action(
    action_type="send_email",
    target="user@example.com",
    parameters={"subject": "...", "body": "..."},
    duration_ms=234,
    success=True,
    irreversible=False,
)
```

### Other Events
- `emit_retrieval()` — Document retrieval from RAG/vector DB
- `emit_memory_read()` — Reading from agent memory
- `emit_memory_write()` — Writing to agent memory
- `emit_policy_decision()` — Policy/governance decisions
- `emit_checkpoint()` — State snapshots for partial replay

## Offline Operation

When the backend is unavailable, events are persisted to SQLite:

```
~/.replayos/events.db  ← Automatic local queue

On recovery, pending events are automatically transmitted to the backend.
```

No configuration needed — it's automatic.

## Performance

- **Event emission**: < 1 µs (just enqueues to async queue)
- **Buffer flush**: Batched every 500ms or 100 events
- **Transport latency**: HTTP POST typically 50-200ms (depends on network)
- **Memory overhead**: ~5KB per agent instance

## Testing

```bash
cd sdk
pip install -e ".[dev]"
pytest tests/ -v
```

## Examples

See `examples/` directory:

- `custom_agent.py` — Decorator pattern for custom agents
- `langchain_react_agent.py` — LangChain callback integration
- `crewai_multi_agent.py` — CrewAI multi-agent system
- `openai_agents_coding_agent.py` — OpenAI Agents SDK integration
- `failure_debugging.py` — Replaying failed executions

## API Reference

### Tracer

```python
class Tracer:
    async def emit(payload, caused_by=None, influenced_by=None) -> UUID
    async def emit_prompt(...) -> UUID
    async def emit_model_response(...) -> UUID
    async def emit_tool_call(...) -> UUID
    async def emit_action(...) -> UUID
    async def emit_retrieval(...) -> UUID
    async def emit_memory_read(...) -> UUID
    async def emit_memory_write(...) -> UUID
    async def emit_checkpoint(...) -> UUID
    async def emit_policy_decision(...) -> UUID
    
    @property
    def pending_count() -> int
    @property
    def total_emitted() -> int
    @property
    def total_flushed() -> int
```

### Decorators

```python
@trace_tool(tool_name=..., description=..., tracer=...)
@trace_agent_action(action_type=..., target=..., irreversible=..., tracer=...)
@trace_llm_call(model_name=..., tracer=...)
def my_function(...): ...
```

### Context Functions

```python
new_trace(agent_id, tenant_id, session_id=None, source_framework=None)
new_span(parent_context=None)
current_context() -> Optional[TraceContext]
context_to_headers(ctx) -> dict
context_from_headers(headers) -> Optional[TraceContext]
```

## Troubleshooting

### Events not reaching backend

1. Check API is running: `curl http://localhost:8000/health`
2. Check local storage: `ls -la ~/.replayos/events.db`
3. Enable debug logging:
   ```python
   import logging
   logging.basicConfig(level=logging.DEBUG)
   ```

### High memory usage

- Reduce `buffer_config.max_size` (default: 10,000)
- Reduce `buffer_config.flush_interval_ms` (default: 500ms)
- Check for event leaks (create new TraceContext regularly)

### Performance overhead

- Ensure tracer is started before emitting: `await tracer.start()`
- Use decorators instead of manual emit() calls (batching is more efficient)
- Batch events in groups

## Support

- GitHub: https://github.com/anthropics/replayos
- Docs: https://replayos.dev/docs/sdk
- Issues: https://github.com/anthropics/replayos/issues

## License

Apache 2.0
