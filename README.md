# TEMPO-MDS: A Temporal Meta-Dataset and Pre-Specified Protocol for Evaluating Data-Intervention Selection in Early Multi-Class Prediction

Each run trains one model on data prepared by one of seventeen data-intervention pipelines, which combine missing-value imputation with class balancing, so the tables record the effect of every pipeline against the no-intervention pipeline of the same situation.

The meta-dataset has two parts, one for early course-quality prediction (CQ) and one for early learning-outcome prediction (LO). Each part is provided as one archive, and both archives belong to this record.

This repository holds the code that produces the meta-dataset and the meta-level analysis. Version `1.0.0-rc.1`; data release `CQ_LO_full_F1F2F3_seeds42_43_44_5subgroups_r3`.

## 1. Contents of the repository

| Path | Content |
|---|---|
| `CQ/`, `LO/` | The two tasks. Label, feature, split, view and audit builders (`Feature_extraction/`, `Feature_extraction_LO/`), registries and per-task model configuration. |
| `modal_jobs/` | Modal entry points: imputation, augmentation, recurrent-model training, sanity facts, fact exports. |
| `imputation_core/`, `augmentation_core/`, `model/`, `metrics_core/`, `release_core/`, `tempo_core/` | Libraries: imputation pipelines (V0, V1, V5, V9, V13), TRAIN-only class balancing (CDSMOTE, SASMOTE, RadiusSMOTE), recurrent models (RNN, LSTM, GRU, BiLSTM) and PatchTST, metric and sanity definitions, release contracts, data-quality metrics. |
| `f3_mantis/` | Frozen MantisV2 encoder with a shared-phase linear probe (tier F3, registered as exploratory). |
| `metamodel/` | Package of the meta-level analysis, version 0.3.1 (26/11/2026), committed unchanged from the delivered package. |
| `tempo_fix/` | Registries (revision 2026-12-06) and the metric/sanity code of the delivered package; committed unchanged, do not edit by hand. |
| `meta_analysis/` | `README.md`: how the ten meta-model configurations were run (`python -m metamodel.cli run ...`). |
| `checks/` | Post hoc analyses and reference tables of the meta-level analysis. |
| `tools/` | Operational scripts: release assembly, subgroup facts, quality checks, metric recovery, evaluation slices, negative controls, delivery verification. |
| `tests/` | Tests of the F3, store and contract code (the other packages carry their own tests under `metamodel/tests/` and `tempo_fix/tests/`). |
| `config/` | Example runtime-path file; no real path is stored. |
| `licenses/` | Full text of the licence of the data tables. |
| Root files | `RUN_GUIDE.md` (stages S0 to S3), `CITATION.cff`, `LICENSE`, `NOTICE`, `DATA-LICENSE.md`, `THIRD_PARTY.md`, `WORKSPACE_LAYOUT.md`, `release_review.md`, `RELEASE_ASSETS_PLAN.md`, `requirements-meta.txt`, the frozen configurations of the meta-level runs, the hash lists of the delivered packages. |

## 2. Reproducing release r3

**Environment.** The base runs used Python 3.12 (Modal and rented GPU hosts; for example the MantisV2 CQ/W2 re-run: Python 3.12.16, PyTorch 2.14.1 with CUDA 13.0, one NVIDIA L4). The meta-level analysis used Python 3.12.1 (CPython, Windows 11, AMD64), the packages of `requirements-meta.txt`, one thread per process (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `LOKY_MAX_CPU_COUNT` set to 1, `PYTHONNOUSERSITE=1`). Scripts that read or write the shared result storage with `rclone` take its root folder id from the environment variable `TEMPO_DRIVE_ROOT_ID`; nothing machine-specific is stored in the repository.

**Order of the steps.** Release r3 is release r2 with the CQ seed-42 rows of the four recurrent models replaced by a re-run, the CQ/W2/MantisV2/seed-42 cell replaced by a re-run, and the accuracy, weighted F1 and ROC-AUC columns recovered from the saved predictions.

1. *Base runs, three seeds (42, 43, 44), seventeen pipelines, three windows.* Stages S0 to S3 as in `RUN_GUIDE.md` (`modal_jobs/`); recurrent models and PatchTST on rented GPUs with `tools/vastai_train_shared.py`; MantisV2 cells with `tools/run_mantis_grid_zstd_20261109.py`.
2. *Facts and subgroups, release r2.* `tools/subgroups_phaseB/build_subgroup_facts.py`, `tools/subgroups_phaseB/assemble_release_5subgroups_20261122.py` (the starting release).
3. *CQ seed-42 recurrent re-run (204 runs).* `tools/r3_assemble_cq.py`, `tools/r3_b2_subgroups_local.py`, `tools/r3_b4_reasons_roles.py`, `tools/r3_legacy_cols.py`, `tools/r3_merge_legacy.py`, `tools/r3_build_release.py`, `tools/r3_finalize_release.py`.
4. *CQ/W2/MantisV2/seed-42 re-run (17 pipelines).* `tools/recompute_mantis_w2_all_facts_20261215.py`, `tools/subgroups_phaseB/build_mantis_w2_subgroup_candidate_20261215.py`, `tools/reassemble_r3_mantis_w2_20261215.py`, `tools/repair_mantis_w2_r3_costs_20261215.py`, `tools/patch_r3_mantis_w2_verified_20261216.py`, `tools/combine_r3_verified_20261216.py`.
5. *Metric recovery (accuracy, weighted F1, ROC-AUC from stored predictions).* `tools/recover_*_20261216.py`, `tools/roc_auc_*_20261216.py`, `tools/finalize_recovered_seed_metrics_20261216.py`, `tools/build_meta_metric_release_20261216.py`.
6. *Meta-level analysis.* Freeze the ten configurations with `tools/prepare_meta_metric_config_20261216.py` (result: `phaseC_frozen_configurations_metric_recovery.json`); run them with `tools/run_meta_metric_recovery_20261216.py` (helpers `tools/run_meta_metric_parallel_20261216.py`, `tools/resume_meta_metric_parallel_20261216.py`, `tools/resume_meta_metric_two_workers_20261216.py`, `tools/run_meta_last_parallel_20261217.py`), with `metamodel/` as described in `meta_analysis/README.md`.
7. *Quality checks.* `tools/delivery_20261217/run_qa_release_candidate.py` with `tools/delivery_20261217/build_qa_outcomes_csv_candidate.py`, `tools/qa07_qa13_mantis_w2_rerun_20261217.py`, `tools/delivery_20261217/qa16_candidate_integrity.py` and `tools/delivery_20261217/qa16_final_integrity.py`, `tools/package_qa17_metric_release_20261217.py`, `tools/qa_meta_runs_20261217.py`; independent verification of the delivery: `tools/verify_w2_delivery_20261217.py`.
8. *Negative controls and slices.* Dtype-preserving permutation control on the r3 meta-level outputs: `tools/negative_control_r3_dtype_preserved_20261219/run_negative_control_r3.py` (step `all`; with `--permutations 5` for the exploratory table), adapted from `run_negative_control_r2.py`. Evaluation slices: `tools/evaluation_slices_r3_20261218.py` and `tools/evaluation_slices_r3_assemble_20261218.py`.

**Run times recorded in the delivery records** (not stored in this repository): the 204-run re-run of the four recurrent models, 14.41 h of total run time (9.94 h of training); the 17 MantisV2 CQ/W2 pipelines, 22.40 h (5.87 h of training); the ten meta-level configurations, one core each, started on 2026-12-16 and completed on 2026-12-17; the dtype-preserving control, 28 to 69 s per configuration (four workers); the five-permutation control, 76 to 193 s per configuration (two workers); the package tests of `metamodel/`, 55 tests in about 11 minutes.

**Which files belong to which release.**

| File or script | Release |
|---|---|
| `phaseC_frozen_configurations_r2.json` (frozen configurations of the meta-level runs of release r2) | r2 |
| `phaseC_frozen_configurations_metric_recovery.json` (frozen configurations of the ten meta-level runs of release r3; copied from the final r3 folder, sha256 `ee795302f56cef3f1e280424a306d932bbc664bd1dd3e16198fb1b9e4d64e8ae`) | r3 |
| `run_negative_control_r2.py`, `checks/writing_side_container_run/negative_control_r2_all_folds.csv`, `checks/writing_side_container_run/negative_control_r2_by_configuration.csv` | r2 |
| `tools/negative_control_r3_dtype_preserved_20261219/run_negative_control_r3.py` | r3 |
| `tools/subgroups_phaseB/run_phasec_r2_controller_20261123.py`, `tools/subgroups_phaseB/finalize_phasec_r2_20261124.py`, `tools/delivery_20261126/qa_tables_b2/run_qa_release_r2.py` | r2 |
| `tools/run_meta_metric_recovery_20261216.py`, `tools/run_b8_repaired_20261216.py`, `tools/delivery_20261217/run_qa_release_candidate.py` | r3 |
| `tools/r3_*.py` and the dated r3 scripts of the steps above | r3 |
| `modal_jobs/verify_lo_r2_ingest.py`, `tools/build_lo_complete_r2_report.py`, `tools/recompute_lo_patchtst_sleak_r2_20261109.py` | r2 (LO) |
| `tools/fix_cq_v2_r2_consistency.py`, `tools/localize_cq_v2_r2_sections.py`, `tools/update_cq_v2_r2_evidence.py` | r2 (CQ report helpers) |
| `metamodel/` (0.3.1), `tempo_fix/` (registry 2026-12-06), `handoff_2026-11-26_tree_sha256.txt`, `handoff_2026-12-06_tree_sha256.txt` | both (the same delivered packages) |

## 3. Tests

`python -m pytest tests tempo_fix/tests metamodel/tests -q`. The result of the run of record is in the description of the pull request that brought release r3 into this branch.

## 4. Data and code availability

**Source data.** The experiments use the MOOCCubeX dataset (Knowledge Engineering Group, Tsinghua University). The data are obtained from the repository of the dataset, https://github.com/THU-KEG/MOOCCubeX, which is released under GPL-3.0. **The raw data and every table at the level of individual learners are not released again by this work**; readers obtain them from the source.

**Archive records.** The work is archived in two linked records.

| Record | DOI | Content | Licence |
|---|---|---|---|
| Code record, *TEMPO-MDS: code of the temporal meta-dataset and of the meta-level analysis* | https://doi.org/10.5281/zenodo.25481356 | the source code of the tagged version (one zip file) | Apache-2.0 |
| Data record, *TEMPO-MDS: meta-dataset of data-intervention effects for early multi-class prediction (release r3) and analysis tables* | https://doi.org/10.5281/zenodo.25480978 | the two archives of the meta-dataset (`meta_dataset_r3_CQ.zip`, `meta_dataset_r3_LO.zip`), the results archive (`results_r3.zip`) and five documents | `GPL-3.0-only` for the tables |

The two DOIs are reserved identifiers of draft records; they resolve only after the records are published.

**Released tables.** The data release `CQ_LO_full_F1F2F3_seeds42_43_44_5subgroups_r3` holds aggregated results of the model runs: metrics per run, phase and subgroup slice, and the experiment configuration of each row. It holds no user, enrollment, course, offering, teacher or school identifier. The number of evaluated samples of each cell is published. The seed-level table has 73,440 rows and 561 columns and the seed-aggregated table has 24,480 rows and 1,797 columns; each of the two archives holds the rows of one task (36,720 and 12,240 rows). Concatenating the tables of the two archives gives the two tables of release r3. `README_DATA.md` of the data record describes the files, the small class counts and the checks.

**Checking the files.** `SHA256SUMS_RECORD.txt` of the data record lists the sha256 of every file of the record. `handoff_2026-12-06_tree_sha256.txt` and `handoff_2026-11-26_tree_sha256.txt` list the sha256 of the delivered packages in this repository; `python run_negative_control_r2.py check` compares the tree with them (see `meta_analysis/README.md`).

## 5. Source dataset

> Jifan Yu, Yuquan Wang, Qingyang Zhong, Gan Luo, Yiming Mao, Kai Sun, Wenzheng Feng, Wei Xu, Shulin Cao, Kaisheng Zeng, Zijun Yao, Lei Hou, Yankai Lin, Peng Li, Jie Zhou, Bin Xu, Juanzi Li, Jie Tang, and Maosong Sun. 2021. MOOCCubeX: A Large Knowledge-centered Repository for Adaptive Learning in MOOCs. In Proceedings of the 30th ACM International Conference on Information & Knowledge Management (CIKM '21), pages 4643-4652. https://doi.org/10.1145/3459637.3482010

## 6. Licences and citation

The code is licensed under the Apache License, Version 2.0 (`LICENSE`, `NOTICE`). The released tables follow the terms of the source data and are released under `GPL-3.0-only` (`DATA-LICENSE.md`, full text in `licenses/GPL-3.0.txt`). Third-party components used by the code and their licences are listed in `THIRD_PARTY.md`. To cite this work, see `CITATION.cff`.
