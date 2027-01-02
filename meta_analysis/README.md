# Reproducing the meta-level analysis

This document and the packages `metamodel/` and `tempo_fix/` hold the code of the meta-level analysis (release identifier `CQ_LO_full_F1F2F3_seeds42_43_44_5subgroups_v1_0`).
`metamodel/` is version 0.3.2 and `tempo_fix/` is registry revision `registries_v1_0` (58 files); both are committed unchanged from the delivered packages, except `metamodel/README_metamodel.md`, the description of the package, which no run reads
(`handoff_metamodel_tree_sha256.txt` lists the sha256 of the 23 files of `metamodel/`; `handoff_tempo_fix_tree_sha256.txt` lists the 58 files of `tempo_fix/`; `.gitattributes` keeps the bytes as delivered, so check the blob, not a checkout that may convert line endings; at the repository root, `sha256sum -c <list>` compares the tree with each list).

## Environment

Python 3.12.1 (CPython), packages as in `requirements-meta.txt` (`pip freeze` of the environment of record: Python 3.12.1, numpy 2.5.4, pandas 3.1.0, scikit-learn 1.9.1).
Every process runs with one thread: `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS` and `LOKY_MAX_CPU_COUNT` set to 1 and `PYTHONNOUSERSITE=1`;
`tools/subgroups_phaseB/run_metamodel_single_core.py` pins one process to one logical CPU (its first argument is the CPU index, the rest are the arguments of `python -m metamodel.cli`). Learners with `n_jobs=-1` resolve to one thread under `LOKY_MAX_CPU_COUNT=1`.
The package writes `code_commit` itself from `git rev-parse HEAD` of the directory it runs in, so the runs are started from a clean checkout of the commit of record, and the value is never written into a table afterwards.

## Inputs

- The meta-dataset: `meta_dataset_seed_agg.parquet` (the input of the runs), `meta_dataset_seed_level.parquet`, `meta_column_dictionary.csv`, `meta_release_manifest.json` (download: see the release assets; not stored in the repository because the tables exceed the file limits). Check the sha256 of the table named in the manifest before a run.
- Frozen configurations: `frozen_configurations.json` (repository root): release identifier `CQ_LO_full_F1F2F3_seeds42_43_44_5subgroups_v1_0` and ten configurations, each with the sha256 of its `MMConfig`, issued before the runs.

## The ten runs

Run from the root of a clean checkout of the repository (the package `metamodel/` must be importable). For each entry `name`, `flags`, `mm_config_sha256` of `frozen_configurations.json`:

```
python tools/subgroups_phaseB/run_metamodel_single_core.py <cpu-index> run \
    --meta <table>/meta_dataset_seed_agg.parquet --out <out>/<name> --release-id CQ_LO_full_F1F2F3_seeds42_43_44_5subgroups_v1_0 \
    --protocols E1-A E1-B E2 E3 --learners L1 L2 L3 L4 --extra-learners L5 L6 --n-trials 50 --learner-seeds 5 \
    <flags> --expect-digest <mm_config_sha256> --progress
```

`--expect-digest` stops the run (exit code 3) before reading any table if the configuration differs from the frozen one; `--digest-only` in place of `--expect-digest <mm_config_sha256> --progress` prints the digest without reading any table. The ten configurations and their digests:

| Name | Flags | Digest (`mm_config_sha256`) |
|---|---|---|
| `full_main_cal_time` | `--design full` | `ce6c248906e6adefbd09ae9c2a9c38d681b7d9098c2f27072421219b619c139b` |
| `full_sens_v1` | `--design full --objective META_PRIMARY_M3_V1` | `4a9b077a7449c97e3158ee92ade0aa3505ef13aba831769a96084586344cf998` |
| `full_sens_energy` | `--design full --accept-energy-estimates` | `5a2b81c84c57ba6cc735ccff84b149ad763ca2dccbc2a177b4f10137903dee16` |
| `full_sens_conservative` | `--design full --conservative` | `21392c9f322644a6f880b7ecccf1de446ad556c563559cf0bd18159418077f9a` |
| `full_obj_perf` | `--design full --objective PAPER_PERF_AXIS` | `4cf7bc1df10b7410e7e397fd82cf92ab4532168b8f9ada5490c69567b4f2d378` |
| `full_obj_macrof1` | `--design full --objective SECONDARY_MACRO_F1` | `e8d2f7c5be68a8a86dc0cc8dedfc3dac0328ac911b68742bc84f5dcda1c728f4` |
| `var_all_only_main` | `--design full --training-subgroups all-only` | `30240c1520aaa802e325026735b793a6453359e0895e0261a9c4d226dc6da5da` |
| `var_task_pooled_main` | `--design full --e1-scope pooled` | `93a3259d90f36533ade85b95e76571a8051bf3bd10ae0f4fba704c983fc86014` |
| `var_all_rows_baselines_main` | `--design full --baseline-scope all-rows` | `fed730d240fbfd381196c839b836d7bad8bba43d41ad66a3f0f1c6735ddd8dd7` |
| `var_drop_small_main` | `--design full --small-subgroups drop-from-training` | `c7b02acceed36e5f1f3dd0c96f894ff72415a66ec9c1fa923611b6a21a1f10dd` |

The runs are independent, one CPU each. A run has no resume: if it stops, it is started again from the beginning.

## Negative control (MQ08) and bootstrap check

The negative control and the bootstrap check use two commands of the analysis package, run from the repository root for each of the ten run folders:

```
python -m metamodel.cli negative-control --meta <release>/meta_dataset_seed_agg.parquet --run-dir <out>/<name> --out <out>/<name>/<sub-folder> --permutations 5
python -m metamodel.cli verify-bootstrap --run-dir <out>/<name>
```

The first command runs the negative control alone on the folds and hyper-parameters of a run and writes `mm_negative_control_check` and, with `--permutations 5`, the labelled table `mm_negative_control_permutations`. The second recomputes the paired bootstrap rows of H1 to H4 of a run and compares them with its `mm_hypotheses`.
The negative control writes to a sub-folder of the run folder; the command refuses to write into the run folder itself. Scripts of the dtype investigation of the negative control are in `tools/mq08_dtype_finding/`.

## Where the other steps live

Subgroup facts, S0 profile v5 and the release assembly: `tools/subgroups_phaseB/`. The checks of the meta-dataset and of the runs: `tools/final_checks/`.
