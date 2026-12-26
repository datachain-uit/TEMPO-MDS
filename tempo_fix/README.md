# tempo_fix: reference modules and registries of the temporal meta-dataset

This package holds the reference implementations and the registries that the experiment code of this repository
follows: the temporal split and its check, the feature dictionary with the label-proxy flag, the sampling targets of
the balancers, the seed derivation, the sanity components with the composite score, additional metrics, the GPU
energy meter, the seen/unseen flags, a set of integrity checks and the keys of the meta-level table.

Every module uses numpy, pandas, scikit-learn and scipy only (pynvml is optional) and is exercised by `tests/` on
synthetic data.

```
pip install numpy pandas scikit-learn scipy pyyaml pytest   # pynvml is needed on a GPU worker only
python -m pytest tempo_fix/tests -q
```

## Modules

The section numbers are those of the design document of the meta-dataset.

| Module | Sections | Content | Main functions |
|---|---|---|---|
| `split_v2.py` | §2.2 | temporal split, QA22 (label-time order), TEMPORAL STRICT/OVERLAP slice, context columns of the windows | `summarize_offerings`, `assign_blocks_v2` (even cut or by `boundaries`), `audit_temporal_overlap`, `qa22`, `strict_flags`, `strict_share_table`, `temporal_profile`, `duration_summary`, `choose_boundaries`, `split_manifest`; `remedy_exclusions` for sensitivity only |
| `feature_dictionary.py` | §2.6 | feature dictionary with `is_label_proxy`, label-proxy audit, QA23 | `build_feature_dictionary`, `regime_columns`, `imputer_predictor_columns`, `audit_label_proxy`, `qa23` |
| `registries.py` | §2.2, §2.3, §2.4, §5.5, §6.10, §6.11, §12.3 | registries of pipelines, models, metrics, sanity score, composite score, seeds, labels and split | `build_pipeline_registry`, `MODEL_REGISTRY`, `METRIC_DEF`, `LABEL_ARTIFACTS`, `SPLIT_REGISTRY`, `SAMPLING_STRATEGY`, `write_registries` |
| `sampling.py` | §2.3, §5.6 | sampling targets of the balancers | `plan_targets`, `summarize`, `grid`, `DEFAULT_SCHEMES` |
| `seeds.py` | §3.1, §3.2 | seeds and run identifier | `seed_bundle`, `derive_seed`, `derive_seed_plan_v1_6` (for comparison only), `run_id`, `canonical_json` |
| `sanity.py` | §6.10, §6.11 | sanity components, S_san+ in its two versions, AccTEMPO_M3 | `compute_sanity`, `s_cal_v2`, `ece_top_label`, `leak_probe_auc`, `s_eff_from_mask`, `geometric_mean`, `acctempo_m3`, `log_decomposition` |
| `metrics_extra.py` | §6.3, §6.8 | additional metrics and the paired bootstrap | `overall_metrics`, `per_class_metrics`, `paired_bootstrap_delta` |
| `energy_nvml.py` | §6.9 | GPU energy read through NVML, cost basis | `GpuEnergyMeter`, `co2e_from_energy`, `cost_basis_for_group` |
| `seen_flags.py` | §2.5 | seen/unseen flags, QA15 | `compute_seen_flags`, `subgroup_slices`, `qa15`, `seen_shares` |
| `qa_checks.py` | §8 | QA03, QA04, QA08, QA09, QA10, QA15, QA18, QA19, QA20, QA22, QA24 | one function `qaNN_*` per check, `run_all` |
| `l3_pilot.py` | §3.1, §4.4 | keys of the meta-level table | `meta_key`, `meta_obs_id`, `rec_group_id`, `build_v0_rows`, `build_column_dictionary` |

## Registries

`registries.py` is the tested reference copy of the registries. `LO/registries.py` is the registry of the experiment
code: it takes its parameter values from `release_core/runtime_config.py` and `release_core/contracts.py`, and the
audit and report tools of the repository read it. The command below writes every registry as JSON and YAML, with
`registry_manifest.json` (the revision name and the sha256 of every registry). The export of the present revision is
in `examples/registries_v1.6/`.

```
python -m tempo_fix.registries out/registries
```

| Export | Content |
|---|---|
| `release_specs` | release identities of the two tasks: split, phase and label versions |
| `feature_source` | feature table in use and its grain |
| `pipeline_registry` | the seventeen pipelines V0 to V16 with the parameters of their imputer and balancer |
| `model_registry` | reference models and probe models with their parameters |
| `metric_def` | metrics, objectives, support flags and bootstrap rules |
| `s_san_formula` | the two versions of the sanity score |
| `acctempo_def` | the composite score |
| `experiment_seeds` | master seeds and derivation of the role seeds |
| `grid_policy` | grid of the recurrent tier and rule of entry into the result tables |
| `rec_rule` | recommendation rule |
| `label_artifacts` | label rules, thresholds, populations and the label-proxy contract |
| `split_registry` | calendar, blocks, windows and QA22 of the two tasks |
| `sampling_strategy` | sampling target of the balancers |

The analysis package `metamodel` reads `pipeline_registry.json`, `rec_rule.json` and `acctempo_def.json` of this
export (option `--registry tempo_fix/examples/registries_v1.6`) and stops when its constants differ from them.

## Split on an enrollment table

```
# audit an existing block assignment only
python -m tempo_fix.split_v2 --enrollments <enrollments_with_labels.parquet> --out out/split --audit-only-blocks <offering_blocks.csv>
# cut the split and run QA22
python -m tempo_fix.split_v2 --enrollments <enrollments_with_labels.parquet> --out out/split
```

The enrollment table needs the columns `enrollment_id`, `offering_id`, `course_id`, `user_id`, `enroll_time`,
`offering_start_date`, `offering_end_date`, `label` (c0, c1, c2) and `timeline_source`. Other names are mapped with
`SplitSchema`. Example outputs on synthetic data are in `examples/split_v2_demo/`;
`python tempo_fix/examples/make_synthetic.py` writes the synthetic table again.

On the real data a purge by start date removes 90 to 100% of the evaluation sets, because offerings run
concurrently. QA22 therefore requires the label-time order (TRAIN ends before VALIDATION and TEST) and evaluation
sets that are not empty. `ev_train_overlap_share` is reported only, nothing is purged, and strict temporal validity
is measured by the TEMPORAL STRICT/OVERLAP slice (`strict_flags`) from the stored predictions.

## What the package does not do

* It does not read the feature store, the checkpoints or the tensors of the project. Its inputs are DataFrames with
  the column names of the design document.
* It does not implement CDSMOTE, SASMOTE or Radius-SMOTE. The registry fixes their `sampling_strategy` only.
* It does not replace the checks that depend on artifacts of their own (QA01, QA02, QA05 to QA07, QA11 to QA14,
  QA16, QA17, QA21).
