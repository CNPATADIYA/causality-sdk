# Create the public GitHub repository

The open-source **`causality-sdk`** Git tree lives at `C:\Users\chira\Desktop\sdk`. This folder is intentionally **outside** the ReplayOS platform monorepo so it has its own Git history and remote.

GitHub CLI is optional. If **`gh`** is installed and authenticated:

```bash
cd C:/Users/chira/Desktop/sdk
git init -b main
git add .
git commit -m "Initial open-source release: causality-sdk 0.1.0"
gh repo create YOUR_ORG/causality-sdk --public --source=. --remote=origin --push
```

If you prefer the website:

1. Create a **new empty public repository** named `causality-sdk` under your GitHub user or organization.
2. Rename the clone URL placeholders in `pyproject.toml` if your org is not `replayos`:

   - `Homepage`
   - `Repository`
   - `Bug Tracker`

   (Search-and-replace `github.com/replayos/causality-sdk`.)

3. From `C:\Users\chira\Desktop\sdk`:

```bash
git init -b main
git add .
git commit -m "Initial open-source release: causality-sdk 0.1.0"
git remote add origin https://github.com/YOUR_ORG/causality-sdk.git
git push -u origin main
```

See [RELEASING.md](RELEASING.md) for TestPyPI, tags, PyPI Trusted Publishing, and aligning with [SYNC_WITH_MONOREPO.md](SYNC_WITH_MONOREPO.md).
