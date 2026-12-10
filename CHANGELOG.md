# Changelog

## Unreleased (branch `kits/t3-names-phones`)

- Person names (`aitextkit.names`): `normalize_name` (versioned rules, `NAME_RULES_VERSION`
  "1"), `name_parts`, `name_key`, `name_similarity` (Jaro-Winkler per part in nasab order)
  and `find_name_duplicates` (candidate groups with ids, scores and part verdicts; names
  only on request; always for human review).
- Phones (`aitextkit.phones`): `normalize_phone` with the rule table `PHONE_RULES` (Sudan,
  Saudi Arabia, Egypt mobile numbers), E.164 and national forms, stable reason codes with
  wording; `detect_entities` shares its digit map and separators.
- Capabilities `text.names.normalize`, `.parts`, `.key`, `.similarity`, `.duplicates` and
  `text.phone.normalize` (none gated).
- Wording for `phone.*` and `names.*`; decisions T-023..T-027; limitations L13, L14.

## 0.1.0a1 (v0, unreleased)

First version, branch `kits/t1-v0`.

- Safe loading: `.txt`, `.csv`, `.tsv`, `.jsonl`, `.json`; BOM, UTF-8 and a reported
  Windows-1256 fallback; limits; row problems; stable error codes.
- Arabic-first normalisation: 12 switchable, counted steps; lossy steps off by default;
  `MATCHING` preset for comparisons; invisible and bidi controls reported by name.
- Entities: URLs, e-mail addresses, phone numbers (Arabic-Indic digits too), mentions,
  hashtags, emoji; counts and offsets only; masking.
- Arabic-aware tokenizer.
- Text profile (`aitextkit.text_profile` 1.0.0): script mix, language hint, heuristic
  dialect hint (always `reliable: false`), flags.
- Dataset layer: `index_texts` (`aitextkit.text_index` 1.0.0), `check_texts`
  (`aitextkit.text_qa` 1.0.0: normalised and near duplicates, leakage, label conflicts,
  balance, shortcuts, privacy), `build_records` (`aitextkit.records` 1.0.0, roles as in
  the sister kits, hashed character n-gram features).
- Guidance block on every result from one wording table.
- Capability registry with gates, calls and tool export; `tools/capabilities.py`,
  `tools/build_records.py`.
- JSON Schemas in `docs/schemas`; CI on three operating systems and Python 3.11-3.13.
