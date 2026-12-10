# Integrating AITextKit (applications and agents)

AITextKit knows nothing about its consumers. An application or an agent depends on it like
on any other package and owns all business meaning.

## Install

Public repository; pin a full commit SHA until a release tag exists (nothing is on PyPI):

```toml
dependencies = ["aitextkit @ git+https://github.com/mohammed0115/AITextKit.git@<sha>"]
```

The consumer inherits `numpy>=2.0,<3`. Slim Docker images need `git` in the build stage to
resolve a `git+https` dependency.

## Independence rules

- AITextKit imports no other kit and no tabular library; no kit imports it. The agent (or
  application) is the only place that joins kits.
- Shapes are mirrored so one reader handles every kit: the `Guidance(summary, caveats,
  next_steps)` block, the capability record and the three tool-export shapes, the records
  roles / dtypes / CSV dialect / sidecar keys.

## Results and schemas

| Result | Schema id | Version | JSON Schema |
|---|---|---|---|
| `TextProfile.to_dict()` | `aitextkit.text_profile` | 1.0.0 | `docs/schemas/text_profile.schema.json` |
| `TextIndex.to_dict()` | `aitextkit.text_index` | 1.0.0 | `docs/schemas/text_index.schema.json` |
| `TextQA.to_dict()` | `aitextkit.text_qa` | 1.0.0 | `docs/schemas/text_qa.schema.json` |
| records `schema.json` | `aitextkit.records` | 1.0.0 | `docs/schemas/records.schema.json` |
| `Capability.to_dict()` | `aitextkit.capability/1` | 1 | `docs/schemas/capability.schema.json` |

Schema versions are independent of the package version. A MINOR bump adds optional fields;
a MAJOR bump breaks readers. Every result carries `guidance`; `NormalizedText.to_dict()`
does too (no schema id: it is a value, not a stored document).

Validators: `aitextkit.dataset.validate_profile`, `validate_index`, `validate_qa`,
`validate_records_schema` ([] means valid).

## The records contract (`aitextkit.records` 1.x)

The same contract as the image kit's records, with another schema id:

1. `schema.json`: `schema == "aitextkit.records"`, major `schema_version == 1`.
2. `csv` dialect block: UTF-8, `,`, `"`, `\n`, header, empty = null, `true` / `false`,
   the formula guard (`text_escape`) on string columns.
3. `files.csv`: plain file name in the same folder; byte count and SHA-256 match.
   `files.parquet` is always `null` in v0.
4. Roles: `id` (exactly one: `text_id`), `path` (`ref`), `target` (`label`), `split`,
   `group` (`group_id`), `feature` (`feat.*`, float64, never empty), `qa`, `meta`.
5. **Model inputs are the `feature` columns only.** Never "every column except the
   target": ids, refs, splits, QA and meta columns identify or describe rows.
6. Use `group_id` as the group of grouped cross-validation (identical, normalised-equal
   and near-identical texts, and declared groups, share it).

A reader written for the image kit's records accepts these files once it accepts the
schema id `aitextkit.records`.

## Capabilities for an agent

```python
from aitextkit import capabilities as caps

tools = caps.export_tools("input_schema")  # or "function_parameters", "json_schema"
caps.describe_capabilities()  # full records, schema aitextkit.capability_list/1
```

| Capability id (tool name) | Gated | Returns |
|---|---|---|
| `text.load` (`text__load`) | yes: reads a file of user text | `LoadedText` (text included) |
| `text.load_table` (`text__load_table`) | yes | `TextTable` (JSON: columns, counts, problems; no cells) |
| `text.normalize` | no | `NormalizedText` |
| `text.profile` | no | `TextProfile` (`aitextkit.text_profile`) |
| `text.entities` | no | `EntityReport` (counts, offsets) |
| `text.mask` | no | `MaskedText` |
| `text.tokenize` | no | `list[str]` |
| `text.dataset.index` | yes: reads every row or file | `TextIndex` |
| `text.dataset.check` | no (works on the in-memory index) | `TextQA` |
| `text.dataset.records.build` | no | `TextRecords` |
| `text.dataset.records.read` | no (feature table, no text) | `TextRecords` |
| `text.dataset.records.write` | yes: writes files | `None` |

- Gate rule (test-enforced): gated exactly when an argument is a path of user text
  (`text_file`, `text_source`) or the capability writes files. `call(...)` raises
  `ApprovalRequiredError` (`capability.approval_required`) unless `approve=True`; the
  person (or the program acting for one) approves, never the agent alone.
- Earlier results are passed as `{"$step": "<name>"}` with `results={"<name>": obj}`;
  the type is checked (`TextIndex`, `TextQA`, `TextRecords`).
- Tool name = capability id with `.` replaced by `__`; `capability_id_for_tool` reverses it.
- Limits and options objects (`LoadLimits`, `QALimits`, `NormalizeOptions`) are JSON
  objects whose fields default to the documented values.

A typical agent plan for "understand this text dataset":

1. `text.dataset.index` (ask approval: it reads the file or folder);
2. `text.dataset.check` on `{"$step": "index"}`; show `guidance` to the person;
3. `text.dataset.records.build`, then `text.dataset.records.write` (ask approval);
4. hand the records folder to a tabular engine, which reads it by roles.

For one text from a conversation, `text.profile` and `text.normalize` need no approval.

## Codes for translation

Every caveat or finding code has one English wording in `aitextkit.guidance.WORDING`
(`meaning`, `text`, `next_step`). An agent that reports in Arabic should translate **by
code** (`TextIndex.caveats()`, `TextQA.caveats()`, `TextRecords.caveats()` give
`(code, message)`; `TextProfile.findings()` gives codes) and fall back to the English text
for unknown codes. Wording never contains user text or personal values.

## Errors

Catch `aitextkit.AITextKitError`; `err.code` is stable (`ERROR_CODES`). Suggested HTTP
mapping for a web upload: `limit.text_too_large` -> 413, `load.unsupported_format` -> 415,
`load.encoding_failed` / `load.malformed` / `load.failed` -> 400.
