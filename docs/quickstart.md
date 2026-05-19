# Quick start — ReplayOS causality-sdk

This package emits structured runtime events from AI agents so downstream systems can store timelines, build causality graphs, and replay/debug decisions.

## Install

```bash
pip install causality-sdk

# Typical agent stack
pip install causality-sdk[langchain,openai]

# Optional: Kafka-compatible broker transport
pip install causality-sdk[kafka]
```

## Concepts

Every emitted record builds on a shared **event envelope**: stable identifiers (`event_id`, `schema_version`), tenancy (`tenant_id`), tracing (`trace_id`, `span_id`), ordering hints (`sequence_number`), and causality fields (`caused_by`, `influenced_by`) so graphs can be derived later.

Event types include (among others):

- `PromptEvent`, `ModelResponseEvent`, `ToolCallEvent`, `RetrievalEvent`
- `MemoryReadEvent`, `MemoryWriteEvent`, `ActionEvent`
- `PolicyDecisionEvent`, `ReplayCheckpointEvent`

The Pydantic definitions live in **`causality_sdk.schemas.events`** in this repository.

## Minimal trace

```python
from causality_sdk import Tracer, TracerConfig, configure, new_trace

configure(
    TracerConfig(
        agent_id="demo-agent",
        tenant_id="demo-tenant",
        api_url="http://localhost:8000",
        source_framework="custom",
    )
)
tracer = __import__("causality_sdk").get_tracer()

async def main():
    await tracer.start()
    with new_trace(agent_id="demo-agent", tenant_id="demo-tenant"):
        await tracer.emit_prompt(user_message="Hello", model_name="demo")
    await tracer.stop()

# Run with asyncio.run(main()) in an async app
```

See the repository **README.md** for LangChain callbacks, OpenAI hooks, and decorators.

## Schema reference (platform)

The canonical narrative schema document for the full ReplayOS platform lives in the platform monorepo **`docs/event-schema.md`**. When developing only the SDK, rely on `causality_sdk.schemas.events` and the JSON schema published with the platform docs if you mirror it.
