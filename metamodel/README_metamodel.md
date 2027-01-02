# metamodel

Code of the assembly of the meta-dataset and of the meta-level analysis. Version 0.3.2.

The package has two parts. The assembly builds the two tables of the meta-dataset from the long fact tables of the training runs. The analysis compares selection strategies on the meta-dataset: baselines, meta-learners, evaluation protocols, metrics, a paired cluster bootstrap and the hypothesis rows. `meta_analysis/README.md` at the root of the repository states how the ten runs of the meta-level analysis are reproduced with this package.

This document describes the package. No run reads it. The other 22 files of the folder are the files with which the runs of the meta-level analysis were made, and `handoff_metamodel_tree_sha256.txt` at the root of the repository lists the sha256 of the 23 files.

In the option values and in the comments of the package, "registered" means fixed in the registries of the project or in the analysis plan before the corresponding runs.

## 1. Modules

| Module | Content |
|---|---|
| `contracts.py` | Constants of the analysis: the thirteen key fields, the grid of pipelines V0 to V16 with the imputer-only reference of each pipeline, the names of the metrics and of the health components, the exponents and the floor of the composites, the tolerance of the recommendation labels (0.005), the grid of cost weights, the rule of the cost basis, the model tiers, the codes of null reasons and of the row status, the feature sets, the protocols, the fields of a bootstrap cluster and the constants of the hypotheses. `load_registry_overrides()` checks the constants against an exported registry. |
| `schema.py` | Role of every column, derived from the naming convention of the columns; `build_column_dictionary`; checks on the inputs of a learner: no restricted, diagnostic, derived, check or provenance column, only the validation columns that the information scenario admits, and no component of the target measured on the evaluated slice. |
| `assemble.py` | Assembly. Long fact tables become `meta_dataset_seed_level`: every row is paired with the no-intervention run and with the imputer-only run, and carries the effects, their two decompositions, the validation copies, the cost block, the state profile, the row-level check flags, the map of null reasons and the row status. The seed-level table becomes `meta_dataset_seed_agg` with seven statistics over the seeds. The recommendation block is derived last: rank, regret, labels, utility by cost weight, cost basis and Pareto flag. |
| `features.py` | Nested feature sets FS0 to FS5 by column role; the three information scenarios (cold start, warm start, full validation); preprocessing fitted on the meta-training rows only. |
| `baselines.py` | Baselines B0 to B7: oracle, no intervention, best pipeline overall, best pipeline per model and phase, thresholds on two state features, nearest neighbours in the state space, selection on validation, and the diagnosis table of TEMPO-DQ applied to the validation point of the no-intervention run. |
| `learners.py` | Meta-learners L1 to L6: elastic net with interactions, extremely randomised trees, gradient-boosted regression (the primary learner), gradient-boosted ranking, a three-class classifier, and two regressors for the two parts of the component decomposition. The inner search minimises the mean regret. Learners with a random component are fitted with five seeds. When LightGBM or Optuna is missing, a fallback is used and recorded in the run registry. |
| `protocols.py` | Folds of the protocols E1-A, E1-B, E2 and E3, and of a fallback split `W0_LOCKED`; checks that the training and test groups are disjoint, that the test window is later and that the inner folds lie inside the training rows; split manifest with sha256. |
| `metrics.py` | Mean, median and 90th percentile of the regret, harm rate, top-1 hit rate, NDCG@3, gain over no intervention, gap closure, rank agreement between objectives, utility regret by cost weight, share of recommendations on the Pareto frontier, prediction errors. Paired cluster bootstrap with 2,000 resamples over clusters of task, window, model and phase, listed in the order of their first appearance in the table; Holm correction. |
| `experiment.py` | `MMConfig`, the frozen configuration with its sha256; the grid of baselines, learners, feature sets and protocols; the permutation control; the hypothesis rows; the output tables; the record of the environment. |
| `verify.py` | `verify_bootstrap` recomputes the paired bootstrap rows of H1 to H4 from the stored recommendations of a run folder and compares them with the stored hypothesis rows. Nothing is fitted. |
| `synthetic.py` | Synthetic fixture with a planted structure, for tests and dry runs only. Every table written from it carries `synthetic = True`. |
| `cli.py` | The six commands of Section 2. |
| `tests/` | 57 tests on the synthetic fixture. |

## 2. Commands

Every command is run as `python -m metamodel.cli <command>` from a folder in which the package can be imported.

| Command | Purpose |
|---|---|
| `assemble` | Builds `meta_dataset_seed_level`, `meta_dataset_seed_agg`, `meta_column_dictionary.csv` and `meta_release_manifest.json` from the fact tables. |
| `run` | Runs the comparison of selection strategies on a table of the meta-dataset and writes the output tables of Section 5. |
| `negative-control` | Runs the permutation control alone, on the folds and with the hyper-parameters of a stored run. |
| `verify-bootstrap` | Recomputes the paired bootstrap rows of H1 to H4 of a stored run and compares them with its stored rows. |
| `env` | Prints the versions of the interpreter and of the libraries, the number of processors and the thread settings. No host name, user name or path is recorded. |
| `synthetic` | Writes the synthetic fixture. |

## 3. Inputs of `assemble`

- `--facts` (required, one or more tables): one row per key, with the metrics of the run after the intervention on that slice. The key has thirteen fields: `task`, `label_rule_version`, `label_threshold_set`, `feature_regime`, `window_id`, `seed`, `phase_id`, `cohort`, `eval_split`, `subgroup_axis`, `subgroup_value`, `model_name`, `pipeline_id`. A key field that a fact table does not carry is passed as `--key name=value`. Column names of the exporter are mapped to the names of the package by `METRIC_ALIASES` of `contracts.py`.
- `--resources`: one row per run with the training time, the total run time, the estimate of the GPU energy and the type of the energy measurement.
- `--state`: the state profile of each slice, with the columns of the dataset, quality and temporal blocks. Without it the feature sets FS1 to FS3 cannot be built, and `run` records them as skipped.
- `--model-context`: the model context by model name. `--f0`: the metrics of a training-free reference, when such a table exists.
- `--registry`: folder of an exported registry against which the constants of the package are checked.
- `--planned-seeds`: the seeds of the design. A row of the seed-aggregated table that lacks one of them is marked `PARTIAL` and does not enter a fit.
- `--accept-energy-estimates`: counts estimates from power sampling as measured energy. Without this option the cost basis of a group is its energy only when every candidate of the group has a measured value in every seed, and the total run time otherwise.
- `--require-subgroups` and `--compare-all-with`: acceptance checks of a table with the five subgroups. The command ends with exit code 2 when a check fails, and the tables are still written.
- `--out`, `--release-id`, `--objective`, `--csv`.

The five subgroups are the whole slice, written `(ALL, ALL)`, and the pairs `(LEARNER, SEEN)`, `(LEARNER, UNSEEN)`, `(COURSE, SEEN)` and `(COURSE, UNSEEN)`. Every pairing of a row, with the no-intervention run, the imputer-only run, the validation copy and the state profile, stays inside one subgroup.

## 4. Options of `run`

`run` reads the seed-aggregated table by default (`--table seed_agg`).

| Objective code (`--objective`) | Target column | Use |
|---|---|---|
| `PAPER_COMPOSITE_CAL` (default) | `acctempo_m3_cal` | composite with the calibration component |
| `PAPER_PERF_AXIS` | `s_perf` | performance component |
| `META_PRIMARY_M3_V1` | `acctempo_m3` | published composite |
| `SECONDARY_MACRO_F1` | `macro_f1` | MacroF1 |

`--protocols` takes any of `E1-A`, `E1-B`, `E2`, `E3` (default `E1-A E1-B`; the transfer hypothesis needs `E2`). `--learners` (default `L1 L2 L3 L4`) and `--extra-learners` (default `L5 L6`) select the meta-learners, `--n-trials` (default 50) the trials of the inner search and `--learner-seeds` (default 5) the seeds of a learner. `--no-b7` leaves B7 out, and `--b7-repair` sets the pipeline that B7 applies in the regions Q3 and Q4 (default `V2`). `--conservative` recommends a pipeline other than V0 only when the largest predicted effect exceeds the tolerance.

`--design full` sets the three options of the first three rows of the next table to the values of its second column. `--design legacy`, the default, sets them to the values of the third column. The last two options have the value of the second column by default under both designs. Each option can be set on its own to run a labelled variant.

| Option | Value under `--design full` | Other value |
|---|---|---|
| `--training-subgroups` | `mandatory`: the learners are fitted on the rows of the five subgroups, and the subgroup is a context feature; the main results are read on the whole slice | `all-only`: rows of the whole slice only |
| `--e1-scope` | `per-task`: under E1-A, E1-B and E3 one model per task and fold, scored on that task | `pooled`: one model for both tasks |
| `--hypothesis-rows` | `registered`: the table of hypothesis rows carries the column `analysis_role` | `primary-only`: one row per hypothesis |
| `--baseline-scope` | `matched`: the baselines and the inner selection use the training rows of the slice on which they are scored | `all-rows`: every training row |
| `--small-subgroups` | `keep`: rows with the small-subgroup flag stay in the fits | `drop-from-training` |

`--design full` stops with an error on a table that holds the whole slice only.

## 5. Output of `run`

- `mm_config.json`: the configuration and its sha256.
- `mm_run_registry`: one row per fitted cell, with its status and its hyper-parameters. `mm_split_manifest`: the folds with their sha256. `mm_fold_composition`: the rows and groups on which each fold was fitted, validated and scored, by slice.
- `mm_predictions`, `mm_recommendations`, `mm_metrics`: by fold, on the whole slice.
- `mm_metrics_joint`: by evaluation unit, that is, each task, the two tasks together, and the two tasks with the two folds of E1.
- `mm_hypotheses`: the hypothesis rows. The column `analysis_role` takes the values `PRIMARY` (E1-B with both tasks, the row on which a hypothesis is decided), `PER_TASK`, `REPLICATION_E1A`, `POOLED_2FOLD` and `TRANSFER_E2`. All rows with a bootstrap p-value form one Holm family.
- `mm_metrics_secondary`, `mm_recommendations_secondary`: the four seen and unseen slices. These rows are descriptive and stand outside the Holm family.
- `mm_negative_control`: the permutation control by fold.
- `mm_feature_importance`, `mm_cost_basis`.

## 6. Frozen configuration

`run --digest-only` prints the configuration and its sha256 without reading a table. `run --expect-digest <sha256>` ends with exit code 3, before any table is read, when the configuration differs from the frozen one. `frozen_configurations.json` at the root of the repository holds the ten configurations of the meta-level analysis with their digests. `--progress` prints one line per learner cell and does not change a result.

## 7. Checks on a stored run

`negative-control --meta <table> --run-dir <run folder> --out <new folder>` reads the configuration, the folds and the hyper-parameters of the primary learner from the run folder. In every fold it fits the control in which the state features are permuted across situations with the type of every column kept, and it fits the model of the run again. A fit that repeats a stored value must reproduce it within `--tol`. The command writes `mm_negative_control_check` and `negative_control_check_summary.json`. With `--permutations K` it also writes `mm_negative_control_permutations`, a table of K permutations in which every permuted learner is fitted with all learner seeds. Every row of that table carries a label that marks it as exploratory.

`verify-bootstrap --run-dir <run folder>` recomputes the rows of H1 to H4 for the four analysis roles from `mm_recommendations` and compares them with `mm_hypotheses` within a tolerance of 1e-12. The exit code is 0 when the verdict is `PASS`.

The learners L2 to L6 are built with `n_jobs=-1`. Their libraries resolve this value through `joblib`, which follows `LOKY_MAX_CPU_COUNT` and not `OMP_NUM_THREADS`. A process that is to use one thread therefore needs `LOKY_MAX_CPU_COUNT=1`.

## 8. Conventions

1. The imputer-only reference of a pipeline without a balancer is the pipeline itself. Its imputation part then equals its effect, and its balancing part is zero.
2. The composite column `acctempo_m4` of the exporter is named `acctempo_m3_cal` in the package. The formula is unchanged.
3. The identities of the effect and of its decompositions are checked with a tolerance of 1e-9, and the recomputation of a composite from its factors with a tolerance of 1e-4.
4. B7 places the no-intervention run on the diagnostic plane with its validation scores and the thresholds 0.75 and 0.70. It keeps V0 in the regions Q1 and Q2 and applies the pipeline of `--b7-repair` in Q3 and Q4.
5. L1 standardises the target before it is fitted. The order of the candidates does not change under this transformation.
6. The package does not compute Shapley-value attributions; the importance scores of the learners are written instead. It does not hold the step that profiles the data state, whose table is an input of `assemble`.

## 9. Tests and dependencies

`python -m pytest metamodel/tests -q` runs the 57 tests on the synthetic fixture.

`requirements.txt` of this folder lists the dependencies: numpy, pandas, scikit-learn, scipy, pyyaml, pyarrow, lightgbm, optuna and pytest. `requirements-meta.txt` at the root of the repository lists the versions of the environment in which the ten runs of the meta-level analysis were made.
