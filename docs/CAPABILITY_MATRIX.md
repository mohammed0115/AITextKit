# Capability matrix (v0, 0.1.0a1)

Status values: **implemented** = code + unit tests; **verified (synthetic)** = checked
against an independent expectation on generated text; **verified (real)** = checked on real
datasets with human expectations. Nothing is *verified (real)* yet (limitations L0).

| # | Capability | API | Status | Tests (file: count) | Oracle | Limits / notes |
|---|---|---|---|---|---|---|
| t1 | Encoding by BOM (UTF-8, UTF-16 LE/BE, UTF-32), strict UTF-8, Windows-1256 fallback reported, binary refused, forced encoding | `decode_bytes`, `load_text` | verified (synthetic) | test_loader: 20 | bytes encoded by Python codecs from known Arabic text | L4; T-003 |
| t2 | Limits: bytes, rows (truncation), columns, line length, text length, files | `LoadLimits` | verified (synthetic) | test_loader, test_dataset_index | sizes at the limit and one above | T-004 |
| t3 | Tables (CSV, TSV, JSONL, JSON array), row problems, no code execution | `load_table` | verified (synthetic) | test_loader | hand-written files; payload strings stay strings | L11 |
| t4 | Normalisation, 12 switchable steps, each counted; lossy steps off by default | `normalize_text`, `NormalizeOptions` | verified (synthetic) | test_normalize: 20 | one table row per step with expected text and count | L7; T-005 |
| t5 | `MATCHING` form joins spelling variants (diacritics, alef, taa marbuta, tatweel, bidi) | `MATCHING`, `match_key` | verified (synthetic) | test_normalize | three spellings of one sentence give one key | T-006 |
| t6 | Invisible and bidi controls removed and reported by name | `find_controls`, `NormalizedText.controls` | verified (synthetic) | test_normalize, test_profile, test_dataset_qa | inserted U+202E, U+200B, U+2066/2069, BEL | T-007 |
| t7 | Entities (URL, e-mail, phone incl. Arabic-Indic digits, mention, hashtag, emoji), masking; values never reported | `detect_entities`, `mask_entities` | verified (synthetic) | test_entities: 11 | hand-placed entities; JSON scanned for the values | L5; T-008 |
| t8 | Arabic-aware tokenizer | `tokenize`, `words` | verified (synthetic) | test_tokenize: 3 | expected token lists | L6; T-009 |
| t9 | Script mix, language hint with confidence and basis | `profile_text` | verified (synthetic) | test_profile: 20 | Arabic, English, mixed, French, Cyrillic, Persian sentences | L2; T-010 |
| t10 | Dialect hint (possible features), always `reliable: false` with caveat | `profile_text().dialect` | implemented | test_profile | one marker sentence per variety; MSA and English give none | L1; T-011 |
| t11 | Flags: empty, whitespace-only, repeated runs, all caps | `TextProfile` | verified (synthetic) | test_profile | counted runs | |
| t12 | Index of tables and folders (layouts, statuses, problems, legacy files, symlinks skipped, max files) | `index_texts` | verified (synthetic) | test_dataset_index: 9 | hand-built tables and trees | L10; T-012, T-013 |
| t13 | Duplicates equal after normalisation; near-duplicates (MinHash + LSH + exact Jaccard) | `check_texts` | verified (synthetic) | test_dataset_qa: 9 | diacritised and spelling variants; sentence + one word; exact Jaccard of known shingles | L8; T-014 |
| t14 | Stable `cluster_id` / `group_id` (smallest member), declared groups, leakage, label conflicts | `check_texts` | verified (synthetic) | test_dataset_qa | expected ids computed from `text_id`s | T-015 |
| t15 | Per-label balance, lengths, languages; shortcut caveats; PII, controls and dialect counts | `TextQA.classes`, `caveats()` | verified (synthetic) | test_dataset_qa | constructed label sets | T-016 |
| t16 | Records with roles, features (length, script, chars, hashed n-grams), formula guard, SHA-256, read back | `build_records`, `TextRecords.write`, `read_records` | verified (synthetic) | test_dataset_records: 8 | round trip; n-gram vector of variants equal; L2 norm 1 | L12; T-017, T-018 |
| t17 | Grouped cross-validation contract on synthetic two-class Arabic texts | records read by roles | verified (synthetic) | test_contract: 2 | stdlib nearest centroid (0.91 locally) and scikit-learn logistic regression with GroupKFold, both >= 0.85 | L3 |
| t18 | Determinism (same bytes across runs and `PYTHONHASHSEED`) | all | verified (synthetic) | test_dataset_index, test_dataset_qa, test_dataset_records | two runs, two processes | |
| t19 | JSON Schemas in code equal `docs/schemas`; validators | `aitextkit.dataset.schemas` | implemented | test_schemas_guidance: 9 | file comparison; broken documents rejected | T-019 |
| t20 | One wording table; every emitted code has wording, every wording is used | `aitextkit.guidance` | implemented | test_schemas_guidance | source scan | T-020 |
| t21 | Capability registry, gates, calls with `$step`, tool export in three shapes | `aitextkit.capabilities` | implemented | test_capabilities: 10 | coverage of every public function; schema of every record; gate rule | T-021 |
| t22 | Package hygiene: numpy-only runtime, no other kit imported, no vendor names | — | implemented | test_package_hygiene: 5 | AST import scan; tracked-file scan | T-001, T-002 |
| t23 | Arabic person-name normalisation (alef, hamza seats, ة, ى, diacritics, tatweel, compounds عبد/ابو/الله/الدين, particles, digits), parts and blocking key | `normalize_name`, `name_parts`, `name_key` | verified (synthetic) | test_names | hand-written spelling pairs; idempotence on 4 000 random strings | L13; T-023 |
| t24 | Name similarity in nasab order (Jaro-Winkler per part, floor, weights, missing parts) | `name_similarity` | verified (synthetic) | test_names | textbook Jaro-Winkler values; variants = 1.0, 3 vs 4 parts >= 0.95, swapped parts < 0.6; symmetry | L13; T-024 |
| t25 | Duplicate-name candidates by blocks, ids and part verdicts only | `find_name_duplicates` | verified (synthetic) | test_names | hand-built class lists with expected groups; JSON scanned for names | L13; T-025 |
| t26 | Mobile phone validation and E.164 normalisation (SD, SA, EG), Arabic-Indic digits, reason codes | `normalize_phone`, `PHONE_RULES` | verified (synthetic) | test_phones | numbers built by hand from the rule table | L14; T-026, T-027 |
