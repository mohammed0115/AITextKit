# Known limitations (v0, 0.1.0a1)

L0. **No real-data evidence.** Every number in this repository comes from synthetic texts.
Thresholds (near-duplicate Jaccard 0.7, minimum 3 words, the per-label caveat limits) are
provisional until they are checked on real datasets with human expectations.

L1. **Dialect hints are heuristics.** A few marker words per variety (Sudanese, Gulf,
Egyptian, Levantine). Many markers are shared between varieties (شنو, ليش, مش, كتير),
some have another meaning in Modern Standard Arabic, spellings vary, and most texts
(nearly all MSA) contain none. A match is a *possible dialectal feature*; `reliable` is
always `false`. Never use it as a label, a filter that decides about people, or evidence of
where someone is from. Other varieties (Maghrebi, Iraqi, Yemeni ...) are not covered.

L2. **Language hints are heuristics.** Script shares plus small function-word lists, not a
language model. Arabic script also writes Persian, Urdu and others: they come out as `ar`
(with `low` confidence when Persian/Urdu letters appear). Latin-script languages other than
English are `unknown`. Arabizi (Arabic in Latin letters, "3arabi") is not recognised as
Arabic. Very short texts get `low` or `medium` confidence.

L3. **No semantic understanding in v0.** Nothing here knows what a text *means*: no
sentiment, topic, entity linking, translation or question answering. The records features
are lexical (lengths, script shares, hashed character n-grams); they can separate topics
with distinct vocabularies, not paraphrases. Sentence embeddings or transformer models are
a future *optional* extra: they need a model download, which will only ever happen with
the operator's explicit consent (model files verified by hash), never automatically.

L4. **Encoding detection is narrow.** Only BOMs, UTF-8 and the Windows-1256 fallback.
UTF-16 without a BOM is refused as binary (NUL bytes). ISO-8859-6 or other legacy code
pages decoded as Windows-1256 can give wrong letters: the result is reported
(`input.legacy_encoding`), not verified; check by eye or pass `encoding=`.

L5. **Entity patterns are heuristics.** Phones are 9-15 digits with common separators: long
account or order numbers can be flagged, and phones written with words or unusual
separators are missed. E-mail addresses with unusual characters may be missed. URLs
without a scheme or `www.` are not detected. Counts are signals for review, not proof.

L6. **Tokenizer.** No clitic segmentation (والكتاب is one word), no sentence splitting, no
handling of languages written without spaces.

L7. **Normalisation side effects.** NFKC expands some ligatures into long phrases (ﷺ) and
changes full-width and superscript characters. Removing ZWJ breaks emoji sequences (family
emoji become separate emoji); removing ZWNJ changes Persian spelling. Lossy steps merge
words that differ in meaning (على / علي, مدرسة / مدرسه).

L8. **Near-duplicates.** LSH can miss a true pair near the threshold (about 1 % at Jaccard
0.7, fewer for more similar pairs); confirmed pairs are exact. Texts shorter than `min_words` words
or 5 characters are compared by exact match only. Template texts (forms, greetings) can
cluster although their content differs. Clusters are connected components: a chain of
pairwise-similar texts can join texts that are not similar to each other.

L9. **Memory and speed.** The index keeps every usable text in memory; profiling and
hashing are pure Python per text (measured: 20 000 short synthetic texts take about 26 s
for index + check + records on one core of the development machine).
`QALimits.max_texts` (200 000) and `max_pair_checks` bound the check.

L10. **No index reload.** `TextIndex.to_dict()` holds no text and there is no `read_index`:
`check_texts` and `build_records` need the index of the same session.

L11. **Table parsing.** CSV fields over 131 072 characters (the `csv` module default) stop
the file (`load.malformed`); `max_text_chars` (100 000) is below it. A minified `.json`
array longer than `max_line_chars` on one line is refused: use JSON Lines.

L12. **Hashed features collide.** Different n-grams share a column (signed hashing makes
collisions cancel on average); feature columns cannot be mapped back to n-grams.

L13. **Names are hard; duplicate candidates need a person.** Different children can share
most of their names (brothers have the same father and grandfather; cousins are often named
after one grandfather; twins can be حسن and حسين). A high score is never proof of one
person: review every group with other fields (birth date, guardian, admission number)
and **never merge or delete records automatically**. Also: one person written in very
different ways is missed (a dropped father's name in the middle, a family name in place
of the grandfather, nicknames, Latin and Arabic spellings of one name); distinct names
that differ by a letter or two count as *similar* (عمر / عمرو, حسن / حسين); names with
one or two parts are capped at 0.6 / 0.9; the prefix ال is not unified (الطيب / طيب);
the compound list is short (T-023). Groups are connected components: a chain can join
records that are not similar to each other. Pair counts grow with the square of a block:
use `block_by` (class, gender, year) on large lists.

L14. **Phone rules are a small table.** Mobile numbers of Sudan, Saudi Arabia and Egypt
only; landlines, short codes and other countries are reported as such, not validated. A
valid result means well-formed against the table as checked on 2026-12-10, not that the
number exists or is in service; numbering plans change (the Sudan rule comes from the
regulator's 2018 presentation). The prefix does not identify the operator (number
portability). Two numbers in one field are refused, not split.
