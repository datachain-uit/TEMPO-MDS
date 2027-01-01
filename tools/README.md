# Scripts of `tools/`

`tools/final_checks/` holds the integrity checks and `tools/record_files/` the scripts that build the files of the data record. The other scripts of this folder were written during the assembly of the meta-dataset. Scripts that only wrote internal reports are not part of this tree.

**Names in paths and arguments.** These scripts keep, in their paths and arguments, the file names of the time they were written (frozen-configuration files, lists of sha256 of the packages, the negative-control script). They are kept unchanged: several of them have their sha256 recorded in the README of the folder they belong to, and an edited script would no longer match that record. The files they cite now have the names below.

**Text put into English.** In some scripts a label, a docstring, or a text that the script writes into a note or a log was put into English. No computation changed.

**Text in Vietnamese.** The files below keep text in Vietnamese, because code or a recorded sha256 depends on their bytes.

| File | Lines | Reason |
|---|---|---|
| `tools/delivery_20261126/errata_e/build_null_errata.py` | 46 | Its text is read and executed by `tools/r3_b4_reasons_roles.py`. The sentences are descriptions written to a working table; the tables of the data record hold reason codes only. |
| `tempo_fix/split_v2.py` | 2 | Label of the total row of a table that the split builder writes. The package `tempo_fix/` is committed unchanged. |
| `tempo_fix/tests/test_split_v2.py` | 1 | Test of that label. |
| `tempo_fix/examples/split_v2_demo/block_label_table_v2.csv` | 1 | Example table with that label. |
| `LO/registries.py` | 1 | An abbreviation in a note of the registry. The text of the registry is not edited. |
| `tools/report_cq_patchtst_v0_v6_20261102.py` | 17 | Writes the Word report that the next four scripts edit. Each of them finds a paragraph or a table header of that report by its Vietnamese text (`startswith`, `in`, match of the header row), so the text of the five scripts is kept together. |
| `tools/append_cq_patchtst_v0_v6_full_facts_20261103.py` | 14 | Same chain: it adds sections to that report, and the next scripts look for their headings and sentences. |
| `tools/finalize_cq_patchtst_cohorts_20261103.py` | 6 | Same chain: it searches the report for the sentences written by the scripts above and replaces them. |
| `tools/correct_cq_salt_status_20261103.py` | 2 | Same chain: it searches the report for a sentence by its Vietnamese text. |
| `tools/add_cq_cost_vnd_20261103.py` | 10 | Same chain: it finds the cost table by the Vietnamese text of its header row and the paragraphs by their first words. |
| `tools/merge_qa_extra2.py` | 6 | Splits the notes of an existing table of outcomes at a Vietnamese marker that the same script appended when it was run before. |
| `tools/delivery_20261126/qa_tables_b2/run_qa_release_r2.py` | 43 | Named by `tools/delivery_20261126/errata_e/build_null_errata.py` and `tools/delivery_20261217/run_qa_release_candidate.py`; its sha256 is recorded in `tools/delivery_20261126/README.md`, so its bytes are kept. |
| `tools/build_cq_current_recurrent_patchtst_report.py` | 5 | Three column names of a small internal table are used as keys in the same function and are kept; all other text of the file is in English. |

The recovery scripts read their archives from a private storage folder; its identifier is not published, and the scripts keep a placeholder in its place.

| Name cited by a script | Current name |
|---|---|
| `phaseC_frozen_configurations.json`, `phaseC_frozen_configurations_r2.json`, `phaseC_frozen_configurations_r3.json`, `phaseC_frozen_configurations_metric_recovery.json` | `frozen_configurations.json` (repository root): the ten configurations with the release identifier and their digests |
| `handoff_2026-11-21_tree_sha256.txt`, `handoff_2026-11-26_tree_sha256.txt` | `handoff_metamodel_tree_sha256.txt` (repository root): sha256 of the files of `metamodel/` |
| `handoff_2026-12-06_tree_sha256.txt` | `handoff_tempo_fix_tree_sha256.txt` (repository root): sha256 of the files of `tempo_fix/` |
| `run_negative_control_r2.py`, `negative_control_r2_*.csv`, `checks/` | not in the tree; the negative control is run with `python -m metamodel.cli negative-control` (see `meta_analysis/README.md`) |
