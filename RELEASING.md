# Releasing causality-sdk

## Prerequisites

- Clean git working tree on `main` at `C:\\Users\\chira\\Desktop\\sdk`.
- PyPI account; package name **`causality-sdk`** registered or available.
- GitHub repository created and **pushed** (see [GITHUB_REPOSITORY_SETUP.md](GITHUB_REPOSITORY_SETUP.md)).

## Test locally (smoke)

```bash
cd C:/Users/chira/Desktop/sdk
python -m venv .venv
.venv\\Scripts\\activate
pip install -U pip build
pip install -e ".[dev,langchain,openai,kafka]"
pytest
python -m build
```

Inspect `dist/` for wheel and sdist.

## TestPyPI

```bash
pip install twine
twine upload --repository testpypi dist/*
pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ causality-sdk==0.1.0
```

(Use the version you built; `--extra-index-url` helps resolve dependencies hosted on prod PyPI.)

## Production PyPI via GitHub Actions (Trusted Publishing)

1. On **pypi.org**, configure **Trusted Publishing** for project **`causality-sdk`** → link this GitHub repository and workflow **`publish`** as described in [PyPI trusted publishers](https://docs.pypi.org/trusted-publishers/).
2. In the GitHub repo, create an **environment** named **`pypi`** (`publish.yml` uses `environment: pypi`). Add protection rules or required reviewers if you want a gate before publish jobs run.
3. Push a Git tag:

```bash
git tag -s v0.1.0 -m "causality-sdk 0.1.0"
git push origin v0.1.0
```

The workflow `.github/workflows/publish.yml` builds with `python -m build` and uploads with **`pypa/gh-action-pypi-publish`**.

If Trusted Publishing is not configured yet, you may upload manually:

```bash
twine upload dist/*
```

## After release

- Bump **`version`** in `pyproject.toml` on `main` for the next development cycle (e.g. `0.2.0.dev0` or patch bump policy you prefer).
- Sync the platform monorepo copy under `<monorepo>/sdk/` per [SYNC_WITH_MONOREPO.md](SYNC_WITH_MONOREPO.md).
