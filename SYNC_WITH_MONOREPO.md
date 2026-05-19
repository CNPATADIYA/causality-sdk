# Syncing with the ReplayOS monorepo

The **canonical open-source codebase** for the Python package is maintained in this repository (`causality-sdk`) at **`C:\\Users\\chira\\Desktop\\sdk`** locally.

The full ReplayOS platform monorepo also contains a nested copy at:

`<monorepo root>\\sdk\\`

## Recommended workflow

1. Develop and release from **`C:\\Users\\chira\\Desktop\\sdk`** → public GitHub → PyPI.
2. When the platform monorepo needs the same code, **copy** or **merge** this tree into `<monorepo>\\sdk\\` (or add the public repo as a **git subtree** **/ submodule**).

Document in the platform README where the OSS source of truth lives:  
`https://github.com/replayos/causality-sdk` (replace `replayos` with your org if forked).

## One-way variants

| Direction | When to use |
|-----------|--------------|
| **OSS → Monorepo** | After tagging a PyPI release, sync into the platform repo so `docker-compose` builds match PyPI. |
| **Monorepo → OSS** | Only if you still edit primarily inside the big repo; copy to Desktop before tagging (avoid drift). |

Pick one authoritative tree and stick to it to avoid divergence.
