# ReplayOS Causality SDK

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![PyPI](https://img.shields.io/pypi/v/causality-sdk?label=pypi)](https://pypi.org/project/causality-sdk/)
[![CI](https://github.com/CNPATADIYA/causality-sdk/actions/workflows/ci.yml/badge.svg)](https://github.com/CNPATADIYA/causality-sdk/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

Production-focused Python SDK for tracing AI agent runtime decisions.

## What it captures

- prompts and model responses
- tool calls and actions
- memory reads/writes
- retrieval events
- policy decisions and replay checkpoints
- distributed trace context (`trace_id`, `span_id`, sequence ordering)

## Installation

```bash
pip install causality-sdk

# Optional integrations
pip install causality-sdk[langchain,openai,crewai]

# Kafka fallback transport
pip install causality-sdk[kafka]
```

## Quick start

`api_url` is optional. If omitted, the SDK defaults to `http://localhost:8000` and will fallback to local SQLite buffering when remote ingest is unavailable.

```python
import asyncio
from causality_sdk import TracerConfig, configure, new_trace

async def main() -> None:
    tracer = configure(
        TracerConfig(
            agent_id="assistant-v1",
            tenant_id="acme",
            source_framework="custom",
            # Optional if you have an ingest API:
            # api_url="http://localhost:8000",
        )
    )

    await tracer.start()
    try:
        with new_trace(agent_id="assistant-v1", tenant_id="acme"):
            await tracer.emit_prompt(user_message="Summarize today's incidents")
    finally:
        await tracer.stop()

asyncio.run(main())
```

## Minimal examples

- [examples/langchain_example.py](examples/langchain_example.py): minimal LangChain callback lifecycle simulation with no model keys required.
- [examples/openai_agents_example.py](examples/openai_agents_example.py): minimal OpenAI interceptor setup using public install/uninstall APIs.

## LangChain callback wiring

```python
from causality_sdk import get_tracer
from causality_sdk.interceptors.langchain import get_langchain_handler

handler = get_langchain_handler(get_tracer())
# pass handler to callbacks=[handler]
```

## Local development

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -U pip
pip install -e ".[dev,langchain,openai,kafka]"
pytest -q
```

## Repository layout

- `causality_sdk/`: SDK source
- `tests/`: unit test suite
- `examples/`: runnable integration samples
- `docs/quickstart.md`: setup walkthrough

## License

Apache-2.0
