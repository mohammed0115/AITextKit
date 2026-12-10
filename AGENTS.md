# AGENTS.md — AITextKit

Rules for every automated engineering agent (of any vendor) and every person working in this
repository. Only the owner can change them.

## 1. Identity

| Item | Value |
|---|---|
| Project | AITextKit: an independent, general-purpose Python library for text, Arabic first |
| Repository | https://github.com/mohammed0115/AITextKit (public) |
| Python package | `aitextkit` |
| Licence | Apache-2.0 |
| Siblings | The data core and the other kits of the same ecosystem: siblings, never dependencies |
| Consumers | Any application or agent; consumers are external |

## 2. Roles

| Role | Authority |
|---|---|
| Owner | Final authority: money, real or client data, licences, releases, PyPI, merges to `main`, tags |
| Technical lead | Architecture, gates, technical decisions, acceptance |
| Implementers | Only inside an authorised task and its files |

Decisions live in `docs/DECISION_LOG.md`; capability status only in
`docs/CAPABILITY_MATRIX.md`.

## 3. Independence (hard rules)

1. **No client or consumer names and no real personal data** in code, tests, fixtures,
   docs, commit messages, branch names or file names. Examples and tests use synthetic,
   generic sentences only.
2. **No other kit is imported** (no `aidatasetkit`, no `aiimagekit`, no agent package), and
   nothing here is imported by them. Shapes (guidance block, capability record, tool export,
   records contract) are mirrored, not shared.
3. **No vendor or assistant names** in files or commit messages, and no co-author trailers.
4. **Never modify other repositories.** Read them only.
5. **No automatic model downloads, no network, no API keys** in library code. Any future
   model extra needs the operator's explicit consent and hash verification.
6. **No PyPI publication, no tags, no push to `main`, no force-push.** Work on your own
   branch.
7. **Licences:** no GPL/AGPL code, no non-commercial or share-alike models or data.

## 4. Engineering invariants

- Runtime dependency: numpy only; the standard library for everything else.
- Untrusted input is hostile: limits on bytes, rows, columns, line and text length, files.
- One error root (`AITextKitError`), stable error codes, frozen result dataclasses with
  `to_dict()`, schema versions independent of the package version, JSON Schemas in
  `docs/schemas` equal to the code.
- Every change to text is counted and reported; every heuristic says it is one; personal
  data is counted, never printed.
- Strict mypy and broad ruff from the first commit; no baselines.
- Determinism: the same input gives the same bytes on every platform and run.

## 5. Gates before every push

```bash
python -m ruff check . && python -m ruff format --check . && python -m mypy && python -m pytest
```

and a scan of tracked files and commit messages for vendor names and co-author trailers
(the hygiene test does the file scan).

## 6. Evidence integrity

Never invent papers, versions, licences or benchmark numbers. Never describe unimplemented
features as existing. A capability is done only with implementation + tests + commit.
