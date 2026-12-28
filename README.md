# TEMPO-MDS: A Temporal Meta-Dataset and Pre-Specified Protocol for Evaluating Data-Intervention Selection in Early Multi-Class Prediction

Each run trains one model on data prepared by one of seventeen data-intervention pipelines, which combine missing-value imputation with class balancing, so the tables record the effect of every pipeline against the no-intervention pipeline of the same situation.

The meta-dataset has two parts, one for early course-quality prediction (CQ) and one for early learning-outcome prediction (LO). Each part is provided as one archive, and both archives belong to the data record.

This repository holds the code that produces the meta-dataset and the meta-level analysis. Version `1.0.0-rc.1`; data release `CQ_LO_full_F1F2F3_seeds42_43_44_5subgroups_v1_0`.

## 1. Contents of the repository

| Path | Content |
|---|---|
| `CQ/`, `LO/` | The two tasks. Label, feature, split, view and audit builders (`Feature_extraction/`, `Feature_extraction_LO/`), registries and per-task model configuration. |
| `modal_jobs/` | Modal entry points: imputation, augmentation, recurrent-model training, sanity facts, fact exports. |
| `imputation_core/`, `augmentation_core/`, `model/`, `metrics_core/`, `release_core/`, `tempo_core/` | Libraries: imputation pipelines (V0, V1, V5, V9, V13), TRAIN-only class balancing (CDSMOTE, SASMOTE, RadiusSMOTE), recurrent models (RNN, LSTM, GRU, BiLSTM) and PatchTST, metric and sanity definitions, release contracts, data-quality metrics. |
| `f3_mantis/` | Frozen MantisV2 encoder with a shared-phase linear probe (tier F3, registered as exploratory). |
| `metamodel/` | Package of the meta-level analysis, version 0.3.2, committed unchanged. |
| `tempo_fix/` | Registries (revision `registries_v1_0`) and the metric/sanity code of the package; committed unchanged, do not edit by hand. |
| `meta_analysis/` | `README.md`: how the ten meta-model configurations were run (`python -m metamodel.cli run ...`). |
| `tools/` | Operational scripts: assembly of the meta-dataset, subgroup facts, quality checks, derived metrics, evaluation slices, negative controls, verification of the files of the data record. |
| `tests/` | Tests of the F3, store and contract code (the other packages carry their own tests under `metamodel/tests/` and `tempo_fix/tests/`). |
| `config/` | Example runtime-path file; no real path is stored. |
| `licenses/` | Full text of the licence of the data tables. |
| Root files | `RUN_GUIDE.md` (stages S0 to S3), `CITATION.cff`, `LICENSE`, `NOTICE`, `DATA-LICENSE.md`, `THIRD_PARTY.md`, `WORKSPACE_LAYOUT.md`, `RELEASE_ASSETS_PLAN.md`, `requirements-meta.txt`, the frozen configurations of the meta-level runs, the hash lists of the packages of the repository. |

**Note on `f3_mantis/`.** The ten files of this folder are kept as they are and are not edited for wording. The docstrings, a comment and two error messages therefore keep references to the internal records of the project: decision and check numbers, the name of an earlier registry revision, and the two sides that wrote and integrated the package. The docstrings of `__init__.py` and `cli.py` also point to a README and a guide that came with the hand-off of the package. These two documents are not part of this repository. The field `scope` of `MANTIS_V2_SPEC` (`f3_mantis/spec.py`) records the plan at the time the specification was frozen. The values of the specification are not edited, because its digest is recorded with every run of the tier. In the analysis of this work, the runs of tier F3 are part of the meta-dataset, and the recommendation groups of the tier are among the groups on which the strategies of the meta-level analysis are compared.

**Note on `metamodel/`.** The 23 files of this folder are kept as they are and are not edited for wording: the runs of the meta-level analysis were made with exactly these files (`handoff_metamodel_tree_sha256.txt`). The comments and docstrings therefore keep references to the internal records of the project (decision and check numbers, dates of decisions, earlier registry revisions, a patch file that is not part of this repository). `README_metamodel.md` is the development record of the package: it is written in Vietnamese and keeps the version history of the package. The description of the analysis in English is `meta_analysis/README.md`. In the code of this repository, the word "pre-registered" refers to what was fixed in the registries of the project or in the analysis plan before the corresponding runs. The analysis plan was not registered in a public registry.

## 2. Reproducing the meta-dataset

**Environment.** The base runs used Python 3.12 (Modal and rented GPU hosts; for the MantisV2 cells: Python 3.12.16, PyTorch 2.14.1 with CUDA 13.0). The meta-level analysis used Python 3.12.1 (CPython, Windows 11, AMD64), the packages of `requirements-meta.txt`, one thread per process (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `LOKY_MAX_CPU_COUNT` set to 1, `PYTHONNOUSERSITE=1`). Scripts that read or write the shared result storage with `rclone` take its root folder id from the environment variable `TEMPO_DRIVE_ROOT_ID`; nothing machine-specific is stored in the repository.

**Order of the steps.**

1. *Base runs, three seeds (42, 43, 44), seventeen pipelines, three windows.* Stages S0 to S3 as in `RUN_GUIDE.md` (`modal_jobs/`); recurrent models and PatchTST on rented GPUs with `tools/vastai_train_shared.py`; MantisV2 cells with `tools/run_mantis_grid_zstd_20261109.py`.
2. *Facts and subgroups.* `tools/subgroups_phaseB/build_subgroup_facts.py` and `tools/subgroups_phaseB/assemble_release_5subgroups_20261122.py` build the table of facts per run, phase and subgroup slice; `tools/r3_assemble_cq.py`, `tools/r3_b2_subgroups_local.py`, `tools/r3_b4_reasons_roles.py`, `tools/r3_legacy_cols.py`, `tools/r3_merge_legacy.py`, `tools/r3_build_release.py` and `tools/r3_finalize_release.py` assemble the tables of the meta-dataset; the cells of MantisV2 CQ/W2 are assembled with `tools/recompute_mantis_w2_all_facts_20261215.py`, `tools/subgroups_phaseB/build_mantis_w2_subgroup_candidate_20261215.py`, `tools/reassemble_r3_mantis_w2_20261215.py`, `tools/repair_mantis_w2_r3_costs_20261215.py`, `tools/patch_r3_mantis_w2_verified_20261216.py` and `tools/combine_r3_verified_20261216.py`.
3. *Accuracy, weighted F1 and ROC-AUC.* Derived from the stored confusion matrices and predictions with `tools/recover_*_20261216.py`, `tools/roc_auc_*_20261216.py`, `tools/finalize_recovered_seed_metrics_20261216.py` and `tools/build_meta_metric_release_20261216.py`.
4. *Meta-level analysis.* The ten configurations are frozen in `frozen_configurations.json` (release identifier `CQ_LO_full_F1F2F3_seeds42_43_44_5subgroups_v1_0`, one digest per configuration, issued before the runs); each is run with `python -m metamodel.cli run ... --expect-digest <digest>` from a clean checkout, and the permutation control with `python -m metamodel.cli negative-control --permutations 5` into a separate sub-folder of each run folder, with `metamodel/` as described in `meta_analysis/README.md`.
5. *Quality checks.* The 24 checks are run by `tools/final_checks/` (`build_qa_outcomes.py` builds the table of outcomes from the evidence files; `qa12_runs.py`, `qa13_checkpoints.py`, `qa21_conditions.py`, `qa21_keys_labels.py`, `qa23_final.py`, `qa_pred_audit.py`, `build_source_catalog.py` and `run_all_qa5.py` produce the evidence); the header of each script names the environment variables that point to the stored inputs.
6. *Negative controls and slices.* Permutation control with dtype-preserving permutations on the outputs of the meta-level runs: `python -m metamodel.cli negative-control --permutations 5` (see step 4). Evaluation slices: `tools/evaluation_slices_r3_20261218.py` and `tools/evaluation_slices_r3_assemble_20261218.py`.
7. *Files of the data record.* The two part archives are built and checked with `tools/record_files/build_meta_dataset_split.py` and `tools/record_files/check_meta_dataset_split.py`.

**Names of the scripts.** Several scripts named above carry a label (`r3`) or a date in their file name. These are the names under which the scripts were written, and they are kept as they are (`tools/README.md`). A label or a date in a file name identifies a script and not a version of the data: this repository describes one data release, `CQ_LO_full_F1F2F3_seeds42_43_44_5subgroups_v1_0`.

**Note on the run manifests.** The key `run_manifest_required` of the split registry lists the fields that the design asked of a run manifest: 18 in `tempo_fix/registries.py` and 10 in `LO/registries.py`. The manifests stored with the 1,836 runs of the base layer hold a part of these fields. 1,562 manifests hold the same ten (`scenario`, `release_id`, `split_version`, `phase_version`, `split_registry_id`, `seed`, `augmentation_seed_policy`, `label_rule_version`, `label_threshold_set`, `model_revision`), and the 274 manifests written by the MantisV2 runner hold two (`release_id`, `seed`). Eight fields are in no manifest. The two lists are kept as they were written.

## 3. Tests

`python -m pytest tests tempo_fix/tests metamodel/tests -q`. Run of record: `tests/` 118 passed in a full clone with the git history, with the variable `TEMPO_FIX_PARENT` set to the folder that contains `tempo_fix/`; in a clean export of the tree without `.git` (`git archive`) 115 passed and 3 skipped (one test is skipped until `TEMPO_FIX_PARENT` is set, two are skipped with the reason "checkout without the CD3 history") (Python 3.12.1 with `mantis-tsfm` 1.1.0 and its dependencies, `zstandard` and `python-docx` installed; the temporary folder needs at least 3 GiB of free space); `tempo_fix/tests` 31 passed; `metamodel/tests` 57 passed (Python 3.12.1, pandas 3.1.0, the environment of the meta-level analysis).

## 4. Data and code availability

**Source data.** The experiments use the MOOCCubeX dataset (Knowledge Engineering Group, Tsinghua University). The data are obtained from the repository of the dataset, https://github.com/THU-KEG/MOOCCubeX, which is released under GPL-3.0. **The raw data and every table at the level of individual learners are not released again by this work**; readers obtain them from the source.

**Archive records.** The work is archived in two linked records.

| Record | DOI | Content | Licence |
|---|---|---|---|
| Code record, *TEMPO-MDS: code of the temporal meta-dataset and of the meta-level analysis* | https://doi.org/10.5281/zenodo.25481356 | the source code of the tagged version (one zip file) | Apache-2.0 |
| Data record, *TEMPO-MDS: meta-dataset of data-intervention effects for early multi-class prediction and analysis tables* | https://doi.org/10.5281/zenodo.25480978 | the two archives of the meta-dataset (`meta_dataset_CQ.zip`, `meta_dataset_LO.zip`), the results archive (`results.zip`) and five documents | `GPL-3.0-only` for the tables |

The two DOIs are reserved identifiers of draft records; they resolve only after the records are published.

**Released tables.** The data release `CQ_LO_full_F1F2F3_seeds42_43_44_5subgroups_v1_0` holds aggregated results of the model runs: metrics per run, phase and subgroup slice, and the experiment configuration of each row. It holds no user, enrollment, course, offering, teacher or school identifier. The number of evaluated samples of each cell is published. The seed-level table has 73,440 rows and 561 columns and the seed-aggregated table has 24,480 rows and 1,797 columns; each of the two archives holds the rows of one task (36,720 and 12,240 rows). Concatenating the tables of the two archives gives the two tables of the meta-dataset. `README_DATA.md` of the data record describes the files, the small class counts and the checks.

**Checking the files.** `SHA256SUMS_RECORD.txt` of the data record lists the sha256 of every file of the record. `handoff_tempo_fix_tree_sha256.txt` and `handoff_metamodel_tree_sha256.txt` list the sha256 of the packages `tempo_fix/` and `metamodel/` in this repository; `sha256sum -c <list>`, run at the repository root, compares the tree with each list.

## 5. Source dataset

> Jifan Yu, Yuquan Wang, Qingyang Zhong, Gan Luo, Yiming Mao, Kai Sun, Wenzheng Feng, Wei Xu, Shulin Cao, Kaisheng Zeng, Zijun Yao, Lei Hou, Yankai Lin, Peng Li, Jie Zhou, Bin Xu, Juanzi Li, Jie Tang, and Maosong Sun. 2021. MOOCCubeX: A Large Knowledge-centered Repository for Adaptive Learning in MOOCs. In Proceedings of the 30th ACM International Conference on Information & Knowledge Management (CIKM '21), pages 4643-4652. https://doi.org/10.1145/3459637.3482010

## 6. Licences and citation

The code is licensed under the Apache License, Version 2.0 (`LICENSE`, `NOTICE`). The released tables follow the terms of the source data and are released under `GPL-3.0-only` (`DATA-LICENSE.md`, full text in `licenses/GPL-3.0.txt`). Third-party components used by the code and their licences are listed in `THIRD_PARTY.md`. To cite this work, see `CITATION.cff`.
