# Scripts of `tools/`

`tools/final_checks/` holds the integrity checks and `tools/record_files/` the scripts that build the files of the data record. The other scripts of this folder were written during the assembly of the meta-dataset.

**Names in paths and arguments.** These scripts keep, in their paths and arguments, the file names of the time they were written (frozen-configuration files, lists of sha256 of the packages, the negative-control script). They are kept unchanged: several of them have their sha256 recorded in the README of the folder they belong to, and an edited script would no longer match that record. The files they cite now have the names below.

The recovery scripts read their archives from a private storage folder; its identifier is not published, and the scripts keep a placeholder in its place.

| Name cited by a script | Current name |
|---|---|
| `phaseC_frozen_configurations.json`, `phaseC_frozen_configurations_r2.json`, `phaseC_frozen_configurations_r3.json`, `phaseC_frozen_configurations_metric_recovery.json` | `frozen_configurations.json` (repository root): the ten configurations with the release identifier and their digests |
| `handoff_2026-11-21_tree_sha256.txt`, `handoff_2026-11-26_tree_sha256.txt` | `handoff_metamodel_tree_sha256.txt` (repository root): sha256 of the files of `metamodel/` |
| `handoff_2026-12-06_tree_sha256.txt` | `handoff_tempo_fix_tree_sha256.txt` (repository root): sha256 of the files of `tempo_fix/` |
| `run_negative_control_r2.py`, `negative_control_r2_*.csv`, `checks/` | not in the tree; the negative control is run with `python -m metamodel.cli negative-control` (see `meta_analysis/README.md`) |
