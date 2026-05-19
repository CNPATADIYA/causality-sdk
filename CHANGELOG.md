# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-05-19

### Added

- Initial open-source release of **`causality-sdk`** as a standalone repository.
- Core tracer, trace context (`trace_id` / `span_id`), async buffer, HTTP transport with retries.
- Optional Kafka (`confluent-kafka`) transport.
- SQLite offline fallback (`LocalStorage`).
- Pydantic v2 event schemas aligned with ReplayOS event envelope design.
- Interceptors: LangChain (`langchain-core`), OpenAI, CrewAI (optional extras).
- Decorators (`trace_tool`, `trace_agent_action`, `trace_llm_call`) and `TracedAgent` wrapper.
- LICENSE (Apache-2.0), community docs, CI and PyPI publishing workflows.

### Notes

- Change `project.urls` in `pyproject.toml` if your GitHub organization is not `replayos`.
