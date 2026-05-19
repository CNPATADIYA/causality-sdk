# Contributing to causality-sdk

Thank you for helping improve the ReplayOS **`causality-sdk`** Python package.

## Developing locally

From the repository root (`C:\\Users\\chira\\Desktop\\sdk`):

```bash
python -m venv .venv
.venv\\Scripts\\activate   # Windows
pip install -e ".[langchain,openai,kafka,dev]"
pytest
ruff check .
black --check .
mypy causality_sdk
```

Optional extras: `.[crewai]` if working on CrewAI integration.

## Pull requests

1. Fork the repo and create a branch from `main`.
2. Keep changes focused; match existing style (`black`/`ruff` settings in `pyproject.toml`).
3. Add or update tests for behavior changes.
4. Ensure **`pytest`** passes in CI locally before opening a PR.

## Repository URL

If this is a fork, update `project.urls` in `pyproject.toml` so PyPI and docs point at your canonical repository.
