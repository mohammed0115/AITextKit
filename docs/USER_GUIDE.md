# AITextKit user guide (v0, 0.1.0a1 + names and phones)

Every example below uses synthetic text. Every result object is a frozen dataclass with
`to_dict()` (JSON-safe) and, for whole results, `guidance()` returning
`Guidance(summary, caveats, next_steps)`.

## 1. Loading text safely (`aitextkit.loader`)

```python
from aitextkit import load_text, load_table, decode_bytes, LoadLimits

doc = load_text("notes.txt")  # one .txt file -> LoadedText
doc.encoding, doc.warnings  # 'cp1256', ('input.legacy_encoding',)
table = load_table("texts.csv")  # .csv / .tsv / .jsonl / .json -> TextTable
table.columns, len(table.rows), table.problems
```

Encoding rules, in order:

1. A byte-order mark decides: UTF-8, UTF-16 LE/BE, UTF-32 LE/BE (mark removed;
   `input.bom_removed`, and `input.utf16_or_utf32` for 16/32-bit files).
2. Without a mark, a NUL byte means binary data: refused (`load.unsupported_format`).
3. Strict UTF-8.
4. Otherwise the fallback, Windows-1256 (legacy Arabic), is tried and **reported**
   (`input.legacy_encoding`). If that decode holds no Arabic letter at all, it is refused
   (`load.encoding_failed`): pass `encoding=` yourself.

`encoding="..."` forces an encoding. Limits (`LoadLimits`): `max_bytes` (64 MiB),
`max_rows` (1 000 000; later rows are not read and the table is `truncated`),
`max_columns` (256), `max_line_chars` (1 000 000), `max_text_chars` (100 000 per dataset
text; longer texts are marked `too_long`), `max_files` (100 000 per folder walk).

Tables are parsed with the standard `csv` module (strict quoting) and `json.loads`; nothing
is evaluated. A row that cannot be used is reported as a `RowProblem` (`row.wrong_width`,
`row.bad_json`, `row.not_object`), never with its content. JSON values that are not strings
become text (`3` -> `"3"`, `true` -> `"true"`, objects -> compact JSON); `null` stays empty.

Errors (all `AITextKitError`, stable `code`): `load.failed`, `load.unsupported_format`,
`load.encoding_failed`, `load.malformed`, `limit.exceeded`, `limit.text_too_large` (with
`limit_name`, `limit_value`, `observed_value`, `unit`), `input.invalid_parameter`,
`capability.approval_required`.

## 2. Normalisation (`aitextkit.normalize`)

```python
from aitextkit import normalize_text, NormalizeOptions, MATCHING

out = normalize_text("ذهبَ الطالـــبُ إلى المدرسةِ", NormalizeOptions(remove_diacritics=True))
out.text  # 'ذهب الطالب إلى المدرسة'
out.changes  # {'remove_controls': 0, 'unicode_form': 0, 'remove_tatweel': 3, 'remove_diacritics': 3, 'whitespace': 0}
out.lossy_steps  # ('remove_diacritics',)
```

| Step | Default | Effect |
|---|---|---|
| `remove_controls` | on | zero-width characters, bidi controls (LRM, RLM, ALM, LRE...RLO, LRI...PDI), C0/C1 controls except tab/LF/CR; each removed kind reported by name in `controls` |
| `unicode_form` | `NFC` | `NFKC` also folds Arabic presentation forms and ligatures (ﻻ -> لا, ﷲ -> الله) and full-width Latin; `none` skips |
| `remove_tatweel` | on | U+0640 |
| `remove_diacritics` | off (lossy) | tashkeel, dagger alef, Quranic marks |
| `unify_alef` | off (lossy) | أ إ آ ٱ ٲ ٳ -> ا |
| `unify_persian` | off (lossy) | ک -> ك, ی -> ي |
| `alef_maqsura_to_ya` | off (lossy) | ى -> ي (على / علي become equal) |
| `taa_marbuta_to_ha` | off (lossy) | ة -> ه (مدرسة / مدرسه become equal) |
| `ascii_digits` | off | ٠-٩ and ۰-۹ -> 0-9 |
| `punctuation` | `keep` | `unify`: quotes, dashes, ellipsis; `ascii`: also ، ؛ ؟ ٪ ٫ ٬ |
| `casefold` | off | Unicode case folding |
| `whitespace` | on | spaces collapsed, CR LF -> LF, at most one blank line, ends stripped |

`MATCHING` turns every lossy step on (with NFKC, ASCII digits and punctuation, case
folding). The dataset layer uses it to *compare* texts and to build n-gram features; never
store or show text in that form. `match_key(text)` gives the `MATCHING` form directly.

## 3. Entities and privacy (`aitextkit.entities`)

```python
from aitextkit import detect_entities, mask_entities

r = detect_entities("راسلني على a@example.org أو ٠٩١٢٣٤٥٦٧٨ #وسم 😀")
r.counts  # {'url': 0, 'email': 1, 'phone': 1, 'mention': 0, 'hashtag': 1, 'emoji': 1}
r.spans  # (('email', 11, 24), ...)  offsets only, never values
mask_entities("...").text  # e-mail, phone, URL, mention -> [EMAIL] [PHONE] [URL] [MENTION]
```

Phones: optional `+`, 9-15 digits with spaces, dots, dashes or parentheses; Arabic-Indic and
Persian digits count; date-like numbers are not phones.

### 3.1 Mobile phone numbers (`aitextkit.phones`)

```python
from aitextkit import normalize_phone, PHONE_RULES

r = normalize_phone("٠٩١٢ ٣٤٥ ٦٧٨")  # country="SD" by default
r.valid, r.e164, r.national, r.reason  # True, '+249912345678', '0912345678', 'phone.ok'
normalize_phone("0501234567", country="SA").e164  # '+966501234567'
normalize_phone("+20 10 1234 5678").country  # 'EG' (the calling code decides)
normalize_phone("0183123456").reason  # 'phone.not_mobile' (a landline)
normalize_phone("0183123456").message  # plain wording of the reason, never the number
```

- Accepted: Arabic-Indic and Persian digits, spaces, dashes, dots, brackets, a `+` or
  `00` prefix, a stray `0` after the country code (`+249 (0) 912 ...`), the country code
  without `+`, a number without its leading `0`.
- Rules (`PHONE_RULES`, data with source and check date): Sudan `+249`, 9 digits after
  the `0`, starting 90, 91, 92, 93, 96, 99, 10, 11 or 12; Saudi Arabia `+966`, `05` + 8
  digits; Egypt `+20`, `01` + 0/1/2/5 + 8 digits.
- Reasons: `phone.ok`, `phone.empty`, `phone.too_long`, `phone.bad_characters`,
  `phone.unsupported_country`, `phone.unknown_country_code`, `phone.wrong_length`,
  `phone.not_mobile`; each has wording (`message`, `next_step`) for a form or a report.
- Mobile numbers only; well-formed is not "in service" (limitations L14).

`detect_entities` finds phone *candidates* in free text with the same digit map and
separators; check each candidate with `normalize_phone`.

## 4. Tokenizer (`aitextkit.tokenize`)

`tokenize(text)` gives words (letters of any script, Arabic marks and tatweel kept inside
the word), numbers (with inner `.` `,` `٫` `٬`) and single symbols. `words(text)` keeps
only words. No clitic splitting.

## 5. Text profile (`aitextkit.profile`)

```python
from aitextkit import profile_text

p = profile_text("ذهبت إلى المكتب ثم opened the laptop")
p.language  # LanguageHint(language='mixed', confidence='medium', basis='...')
p.counts.arabic, p.counts.latin
p.findings()  # ('text.mixed_script',)
p.to_dict()  # schema aitextkit.text_profile 1.0.0
```

- `language`: `ar` (Arabic-script letters >= 80 %), `en` (Latin >= 80 % and English
  function words), `mixed` (both >= 20 %), else `unknown`. Confidence `high` needs 5+
  words and a function word; Persian/Urdu letters lower an `ar` hint to `low`.
- `dialect`: only for `ar` / `mixed` texts; marker words per variety (`sudanese`, `gulf`,
  `egyptian`, `levantine`); `reliable` is always `false` and a caveat is always attached.
- flags: `empty`, `whitespace_only`, runs of 4+ repeated characters, all-caps Latin.
- `controls` (invisible characters by name) and entity counts.

## 5.1 Person names (`aitextkit.names`)

Arabic person names written by different people rarely match character for character:
أحمد / احمد, فاطمة / فاطمه, عبد الله / عبدالله, أبو بكر / ابوبكر, a 3-part name next to a
4-part one. These functions compare names; they never transliterate and never correct.

```python
from aitextkit import normalize_name, name_parts, name_key, name_similarity

normalize_name("مُحَمَّد أحمد عبد الله")  # 'محمد احمد عبدالله'
normalize_name("محمد بن علي", drop_particles=True)  # 'محمد علي'
name_parts("فاطمة بنت عمر حسن")  # ('فاطمه', 'عمر', 'حسن')
name_key("محمد أحمد عبد الله الحسن", parts=2)  # 'محمد احمد'  (a blocking key)
name_similarity("فاطمة عمر حسن", "فاطمه عمر حسن عثمان")  # 0.97  (one part missing)
name_similarity("محمد أحمد علي", "محمد علي أحمد")  # 0.4167 (father and grandfather swapped)
name_similarity("محمد أحمد علي", "أحمد أحمد علي")  # 0.5833 (brothers)
```

Normalisation rules (version `NAME_RULES_VERSION` = "1"; rebuild stored keys when it
changes):

| Rule | Example |
|---|---|
| NFKC, invisible characters, diacritics, tatweel removed | مُحَمَّـد -> محمد |
| alef forms أ إ آ ٱ -> ا | إبراهيم -> ابراهيم |
| hamza seats ؤ -> و, ئ -> ي (the hamza on the line ء is kept) | فائزة -> فايزه; علاء stays |
| ة -> ه, ى -> ي, Persian ک ی -> ك ي | مصطفى -> مصطفي |
| Arabic-Indic digits -> ASCII; Latin case-folded; punctuation -> space | |
| عبد + next word joined | عبد الرحمن -> عبدالرحمن |
| ابو / ابا / ابي + next word -> ابو... | أبا بكر -> ابوبكر |
| الله, الدين, الرحمن, الرسول, النبي joined to the word before | نور الدين -> نورالدين |
| ابن -> بن; `drop_particles` removes بن / بنت (not as the first word) | |

`name_similarity` aligns the parts in order (given name, father, grandfather, ...), scores
each pair with Jaro-Winkler, counts a pair under 0.88 as different, weights the given name
most (1.0, 0.8, 0.6, 0.5, then 0.4), takes 0.03 off per missing part and caps names of one
or two parts at 0.6 and 0.9.

### Duplicate candidates

```python
from aitextkit import find_name_duplicates

rows = [
    {"id": "s1", "first": "محمد", "father": "أحمد", "grand": "عبد الله", "class": "3A"},
    {"id": "s2", "first": "مُحمد", "father": "احمد", "grand": "عبدالله", "class": "3A"},
    {"id": "s3", "first": "أحمد", "father": "أحمد", "grand": "عبد الله", "class": "3A"},
]
r = find_name_duplicates(rows, key_fields=("first", "father", "grand"), block_by=("class",))
r.groups[0].ids  # ('s1', 's2'); s3 (a brother) is not grouped
r.groups[0].pairs[0].parts  # ('exact', 'exact', 'exact'); score 1.0
r.guidance().next_steps[0]  # a person reviews every group; never merge automatically
```

- Records are plain dicts; `id_field` (default `"id"`, else the position) names them;
  `key_fields` are joined in order into the full name; `block_by` fields must be equal
  for two records to be compared (class, gender, year).
- Results hold ids, scores and per-part verdicts (`exact`, `similar`, `different`,
  `missing`); the normalised names only with `include_names=True`.
- `max_pairs` (5 000 000) bounds the work (`ResourceLimitError`).
- **Never merge records on this score** (limitations L13): brothers and cousins share
  most of their names.

## 6. Datasets (`aitextkit.dataset`)

### 6.1 Index

```python
from aitextkit.dataset import index_texts

index = index_texts(
    "texts.csv",
    text_column="text",
    label_column="label",
    split_column="split",
    group_column="author",
)
index = index_texts("corpus/")  # folder: <label>/<file>.txt or <split>/<label>/<file>.txt
```

- `text_id` = SHA-256 of the text in NFC (UTF-8). Identical texts share it.
- `ref` = `row:<n>` (1-based data row / JSON line) or the file path relative to the folder.
- Statuses: `ok`, `empty`, `too_long`, `missing_text`, `unreadable`, `too_large`.
- Split values are lower-cased and aliased (`training` -> `train`, `valid`, `validation`,
  `dev` -> `val`, `testing` -> `test`).
- Folder walks skip hidden entries and symbolic links (reported), ignore non-`.txt` files
  (counted) and stop at `max_files` (`truncated`).
- The texts stay in memory (`index.text(text_id)`); `to_dict()` holds no text.

### 6.2 Check

```python
from aitextkit.dataset import check_texts, QALimits

qa = check_texts(index, near_threshold=0.7, min_words=3, limits=QALimits())
qa.caveats()
qa.clusters()
qa.leaks
qa.label_conflicts
qa.classes
```

- Texts equal in their `MATCHING` form (diacritics, alef forms, taa marbuta, digits,
  punctuation, case, spacing, invisible characters) form one cluster.
- Near-duplicates: character 5-grams of the `MATCHING` form, MinHash (64) + LSH (16 x 4),
  each candidate confirmed by exact Jaccard >= `near_threshold`. Texts under `min_words`
  words join by exact match only.
- `cluster_id` and `group_id` are the smallest `text_id` of the cluster / group (groups
  also join rows that share a `group_column` value).
- Leaks: groups with rows in more than one split. Conflicts: clusters with more than one
  label.
- Per label: distinct texts, rows, word and character statistics, language hints, Arabic
  share, too-short texts, texts with personal data or dialect markers.
- Caveats also cover length or language differing by label (shortcuts), language mix,
  personal data (counts only), invisible characters, possible dialectal features.

### 6.3 Records

```python
from aitextkit.dataset import build_records, read_records

records = build_records(
    index, qa, features=["length", "script", "chars", "ngram"], ngram_dims=256, ngram_range=(2, 4)
)
records.write("records/")  # records.csv + schema.json
back = read_records("records/")  # sidecar validated, CSV SHA-256 and header checked
```

| Role | Columns |
|---|---|
| id | `text_id` |
| path | `ref` |
| target | `label` |
| split | `split` |
| group | `group_id` |
| feature | `feat.length.*` (4), `feat.script.*` (4), `feat.chars.*` (5), `feat.ngram.*` (`ngram_dims`) |
| qa | `status`, `language`, `cluster_id`, `near_dup`, `leak`, `label_conflict`, `too_short`, `pii_count`, `controls`, `dialect_hint` |
| meta | `n_refs`, `chars`, `words` |

The n-gram family is a signed hashed bag of character n-grams of the `MATCHING` form
(tokens padded `<token>`, BLAKE2b, column `h mod dims`, sign from bit 63, L2-normalised).
The texts are not written. String cells starting with `= + - @`, tab, CR or `'` get a
leading `'` (spreadsheet formula guard); readers remove one.

## 7. Guidance (`aitextkit.guidance`)

Every code (`input.*`, `text.*`, `normalize.*`, `dataset.*`, `qa.*`, `records.*`) has one
entry in `WORDING`: its meaning, the caveat text template and the next step. The texts
never contain user text or personal values. Agents can translate by code.

## 8. Capabilities (`aitextkit.capabilities`)

```python
from aitextkit import capabilities as caps

caps.export_tools("input_schema")  # tool definitions for an agent
caps.call("text.profile", {"text": "..."})
index = caps.call("text.dataset.index", {"source": "texts.csv"}, approve=True)
qa = caps.call("text.dataset.check", {"index": {"$step": "index"}}, results={"index": index})
```

`python tools/capabilities.py [--available] [--tools input_schema]` prints the registry.
See `docs/INTEGRATION.md` for gates and step references.

## 9. Command line

`python tools/build_records.py <table-or-folder> --out records/ [--label-column label]
[--split-column split] [--group-column author] [--qa-out qa.json] [--index-out index.json]`
prints the three summaries and exits 1 when texts were excluded, a limit was reached,
texts leak between splits or there are no rows.
