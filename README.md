# AITextKit

General-purpose text intelligence, **Arabic first** (Modern Standard Arabic and dialects),
English second: safe loading, normalisation, profiling, dataset quality checks, and a
feature table with column roles, each result with a plain-language guidance block.

- Runtime dependency: `numpy` only. No model, no network, no download.
- Every step that changes text says so; every heuristic (language, dialect) says it is one.
- Personal data (e-mail addresses, phone numbers) is counted and can be masked; it is never
  printed in a report.
- A capability registry (`aitextkit.capabilities`) describes every operation for agents and
  tools, with gates for reading user files and writing files.

Status: **0.1.0a1 (v0)**, alpha. Licence: Apache-2.0. Not on PyPI.

## Install

```bash
pip install "aitextkit @ git+https://github.com/mohammed0115/AITextKit.git@<commit-sha>"
```

Python 3.11-3.13. Optional, test-only extra: `interop` (pandas, scikit-learn).

## Quick start

```python
import aitextkit as atk

# one text
p = atk.profile_text("يا زول الأكل دا شنو، حلو شديد")
p.language.language, p.language.confidence  # ('ar', 'medium')
p.dialect.candidates, p.dialect.reliable  # (('sudanese',), False)  -- a heuristic
print(p.guidance().caveats)

# normalisation: every step switchable, every change counted
n = atk.normalize_text("أَهْلاً\u202e بالـــعالم ١٢٣", atk.MATCHING)
n.text  # 'اهلا بالعالم 123'
n.controls  # {'U+202E RIGHT-TO-LEFT OVERRIDE': 1}

# privacy
atk.mask_entities("اتصل على 0912345678 أو راسل orders@example.org").text
# 'اتصل على [PHONE] أو راسل [EMAIL]'

# phones and person names (records: ids and scores only; a person reviews every group)
atk.normalize_phone("٠٩١٢ ٣٤٥ ٦٧٨").e164  # '+249912345678'
atk.name_similarity("عبد الله أحمد علي", "عبدالله احمد علي")  # 1.0

# a dataset: index -> check -> records (records.csv + schema.json with column roles)
from aitextkit.dataset import index_texts, check_texts, build_records

index = index_texts("texts.csv", text_column="text", label_column="label", split_column="split")
qa = check_texts(index)
records = build_records(index, qa)
records.write("records/")
```

### A real run

Eight synthetic rows (`texts.csv`: two labels, a diacritised copy of a training sentence in
the test split, a row with a phone number and an e-mail address, a dialect sentence, an
empty row):

```text
$ python tools/build_records.py texts.csv --label-column label --split-column split --out records
8 row(s) or file(s) indexed (table), 7 usable, 2 label(s), 2 caveat(s).
  - 1 row(s) or file(s) cannot be used (text.empty 1).
  - Labels with fewer than 10 usable texts: cooking 4, weather 3.
7 distinct text(s) checked; 1 leak group(s), 0 label conflict(s), 1 duplicate cluster(s); 7 caveat(s).
  - 1 group(s) of identical or near-identical texts sit in more than one split: scores measured on the evaluation split look better than they are.
  - 1 set(s) of 2 distinct texts are equal after normalisation (diacritics, alef forms, digits, punctuation, case or spacing differ).
  - 1 row(s) or file(s) hold an empty text (not checked, not in the records).
  - Labels with fewer than 10 distinct texts: cooking 4, weather 3.
  - Language hints in the texts: ar 86%, mixed 14%. Language-specific steps (normalisation, word lists) fit some texts better than others.
  - Privacy: 1 text(s) hold personal data: 1 e-mail address(es), 1 phone number(s) (values not shown).
  - 1 Arabic text(s) show possible dialectal features (sudanese 1). A keyword heuristic, not a reliable dialect label.
7 row(s), 269 feature column(s), 6 group(s), 0 text(s) excluded; 1 caveat(s).
  - 2 row(s) belong to a group with texts in more than one split: the split column leaks; split or cross-validate by group_id instead.
$ echo $?
1
```

The exit code is 1 because texts leak between splits. `records/records.csv` starts with
`text_id,ref,label,split,group_id,feat.length.log_chars,...`; `records/schema.json` gives
every column its role (`id`, `path`, `target`, `split`, `group`, `feature`, `qa`, `meta`).
Train on `feature` columns only, with `group_id` as the group column.

## Documentation

- [docs/USER_GUIDE.md](docs/USER_GUIDE.md): every module with examples
- [docs/INTEGRATION.md](docs/INTEGRATION.md): contracts for applications and agents
- [docs/CAPABILITY_MATRIX.md](docs/CAPABILITY_MATRIX.md): what exists and how it is tested
- [docs/limitations.md](docs/limitations.md): what it cannot do (read this)
- [docs/DECISION_LOG.md](docs/DECISION_LOG.md): decisions T-001 onwards
- [docs/schemas/](docs/schemas/): JSON Schemas of every result
- [CHANGELOG.md](CHANGELOG.md)

## Development

```bash
python -m pip install -e ".[dev]"
python -m ruff check . && python -m ruff format --check . && python -m mypy && python -m pytest
```
