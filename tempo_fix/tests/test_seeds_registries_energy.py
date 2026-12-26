import json
import os
import pathlib
import re

import pytest

from tempo_fix import seeds, registries
from tempo_fix import energy_nvml as en


def test_seed_derivation_matches_cd3_model_app():
    import hashlib
    def role_seed(master, role, task, window, pipeline_id, model_name):
        payload = f"{master}|{role}|{task}|{window}|{pipeline_id}|{model_name}".encode("utf-8")
        return int(hashlib.sha256(payload).hexdigest()[:8], 16) % (2 ** 31 - 1)
    b = seeds.seed_bundle(42, 'CQ', 'W1', 'V14', 'LSTM')
    assert b == seeds.seed_bundle(42, 'CQ', 'W1', 'V14', 'LSTM')
    assert b['seed_model'] == role_seed(42, 'model', 'CQ', 'W1', 'V14', 'LSTM')
    assert b['seed_dataloader'] == role_seed(42, 'dataloader', 'CQ', 'W1', 'V14', 'LSTM')
    assert b['seed_sampler'] == b['seed_augmentation'] == 42 and b['seed_preprocess'] == 20260922
    assert all(0 <= v < 2 ** 31 for v in b.values() if v is not None)
    assert seeds.derive_seed(42, 'model', 'CQ', 'W1', 'V0', 'RNN') != seeds.derive_seed(43, 'model', 'CQ', 'W1', 'V0', 'RNN')
    assert seeds.derive_seed(42, 'model', 'CQ', 'W1', 'V0', 'RNN') != seeds.derive_seed(42, 'model', 'CQ', 'W1', 'V0', 'LSTM')
    v0 = seeds.seed_bundle(42, 'CQ', 'W1', 'V0', 'RNN', has_balancer=False)
    assert v0['seed_sampler'] is None and v0['seed_augmentation'] is None
    assert seeds.seed_bundle(43, 'LO', 'W2', 'V4', 'GRU', augmentation_seed=42)['seed_augmentation'] == 42
    assert seeds.MASTER_SEEDS == (42, 43, 44) and seeds.AUGMENTATION_SEED_POLICY == 'MATCH_MASTER_SEED'
    assert seeds.SEED_PREPROCESS_PLAN_V1_6 == seeds.derive_seed_plan_v1_6(0, 'preprocess') == 4072383768
    assert 'augmentation_seed' in seeds.RUN_ID_FIELDS


def test_run_id_and_canonical_json():
    cfg = {k: 'x' for k in seeds.RUN_ID_FIELDS}
    rid = seeds.run_id(cfg)
    assert len(rid) == 64 and rid == seeds.run_id(dict(reversed(list(cfg.items()))))
    with pytest.raises(KeyError):
        seeds.run_id({'task': 'CQ'})
    assert seeds.canonical_json({'b': 1, 'a': [1, 2]}) == '{"a":[1,2],"b":1}'
    assert seeds.attempt_id(rid, 3).endswith('-0003')


def test_pipeline_registry_matches_plan(tmp_path):
    rows = registries.build_pipeline_registry()
    registries.validate_pipeline_registry(rows)
    by = {r['pipeline_id']: r for r in rows}
    assert by['V0']['is_no_intervention'] == 1 and by['V0']['v0_fill_rule'] == 'ZERO_RAW_PRE_TRANSFORM'
    assert by['V14']['imputer'] == 'MICE' and by['V14']['balancer'] == 'CDSMOTE' and by['V14']['imputer_only_ref'] == 'V13'
    assert by['V4']['balancer_params']['ir_target'] == 10
    assert by['V16']['pipeline_name'] == 'V16-MICE-RadiusSMOTE'
    man = registries.write_registries(str(tmp_path))
    assert set(man) >= {'pipeline_registry', 'model_registry', 'metric_def', 's_san_formula', 'acctempo_def', 'rec_rule'}
    assert os.path.exists(tmp_path / 'registry_manifest.json') and os.path.exists(tmp_path / 'pipeline_registry.yaml')
    assert man['pipeline_registry'] == registries.write_registries(str(tmp_path))['pipeline_registry']
    md = registries.METRIC_DEF
    assert md['class_index']['CQ'] == {'c0': 'W', 'c1': 'A', 'c2': 'G'}
    assert [m for m in registries.MODEL_REGISTRY if m['model_name'] == 'RNN'][0]['selection_metric'] == 'MEAN_PHASE_MACRO_F1'
    assert by['V1']['imputer_only_ref'] == 'V1' and by['V5']['imputer_only_ref'] == 'V5' and by['V13']['imputer_only_ref'] == 'V13'


def test_metric_label_and_split_values():
    md = registries.METRIC_DEF
    assert md['metric_def_version'] == 'metric_def_v1.3'
    v13 = md['objectives_v1_3']
    assert v13['objectives'] == {'PAPER_COMPOSITE_CAL': 'acctempo_m3_cal', 'PAPER_PERF_AXIS': 's_perf', 'META_PRIMARY_M3_V1': 'acctempo_m3', 'SECONDARY_MACRO_F1': 'macro_f1'}
    assert all(v13['hypothesis_objectives'][h] == 'PAPER_COMPOSITE_CAL' for h in ('H1', 'H2', 'H3', 'H4', 'H5', 'H6', 'H8')) and v13['hypothesis_objectives']['H7'].startswith('PAPER_COMPOSITE_CAL vs')
    assert md['cluster_bootstrap']['rule'].startswith('when n_offerings_with_class <= 2')
    assert md['course_score_ceiling_observed']['model_input'].startswith('FORBIDDEN')
    assert 'course_score_ceiling_observed' in md['prediction_level_context_columns']
    assert md['support_flags']['small_support_flag']['rule'] == 'n_support < 400'
    assert md['support_flags']['small_subgroup_flag']['rule'] == 'n_g < 30 or any class support < 5'
    assert md['checkpoint_selection']['metric'] == 'MEAN_PHASE_MACRO_F1' and md['checkpoint_selection']['split'] == 'VALIDATION'
    assert 'long_offering_flag' in md['prediction_level_context_columns']
    lo = registries.LABEL_ARTIFACTS['LO']
    assert lo['label_rule_version'] == 'lo_final_score_catalog_normalized_v3_1'
    assert lo['structural_bound'] == [0.0, 100.0] and lo['thresholds']['E'] == '[85, 100]'
    assert 'TEMPO_LEGACY_CLIP' in lo['sensitivity_sets']
    c = lo['cohort']
    assert sum(c['class_counts'].values()) == c['eligible_enrollments'] == 2605423
    assert c['exclusion_reasons']['no_scored_signal_in_course']['enrollments'] == 172003
    assert sum(v['enrollments'] for v in c['exclusion_reasons'].values()) + c['eligible_enrollments'] == c['raw_enrollments'] == 11807090
    pc = lo['proxy_contract']
    assert sum(len(v) for v in pc['canonical_fields'].values()) == pc['n_canonical_fields'] == 19
    assert pc['names_to_confirm'] == [] and 'assignment_problem_catalog_count' in pc['canonical_fields']['problem']
    cs = lo['course_score_ceiling']['by_slice']
    assert sum(v['enrollments'] for v in cs.values()) == 2605423
    assert sum(v['ceiling_ge_60'] for v in cs.values()) == lo['course_score_ceiling']['ceiling_ge_60']['enrollments'] == 936819
    assert sum(v['ceiling_ge_85'] for v in cs.values()) == lo['course_score_ceiling']['ceiling_ge_85']['enrollments'] == 233029
    assert lo['label_status'].startswith('FINAL')
    sr = registries.SPLIT_REGISTRY
    assert sr['calendar']['slice_boundaries'] == {'T1': '2020-09-13', 'T2': '2020-12-31', 'T3': '2022-01-18'}
    assert sr['calendar']['tau_w']['W3'] == '2020-12-31' and sr['purge_mode'] == 'NONE' and sr['qa22']['min_eval_enrollments'] == 1
    for task, d in sr['tasks'].items():
        assert sum(d['blocks'].values()) == d['population'], task
    assert sr['tasks']['CQ']['split_version'] == 'v2_2' and sr['tasks']['LO']['split_version'] == 'v3_1'
    bc = sr['tasks']['LO']['block_classes']
    assert all(sum(bc[b].values()) == sr['tasks']['LO']['blocks'][b] for b in bc)
    assert sum(d['c2'] for d in bc.values()) == 2003 and sum(d['c1'] for d in bc.values()) == 6996
    assert lo['course_score_ceiling']['ceiling_below_60']['courses'] == 493
    assert len(lo['proxy_contract']['current_grade_group']['columns']) == 9
    assert sr['tasks']['CQ']['pairing'] == 'balanced' and sr['tasks']['LO']['pairing'] == 'rarest_first'
    assert sr['long_offering']['decision'] == 'KEEP_UNITS' and sr['long_offering']['threshold_days'] == 270
    assert 'ev_train_overlap_share' in sr['overlap_metrics'] and 'p1_cutoff_overlap_share' in sr['overlap_metrics']


def test_runtime_parameters_seeds_and_release_alignment():
    r = registries
    assert r.MICE_PARAMS['max_iter'] == 3 and r.MICE_PARAMS['fit_sample_rows'] == 1000000 and r.MICE_PARAMS['tol'] == 1e-3
    assert r.EXTRATREES_PARAMS['n_estimators'] == 1 and r.EXTRATREES_PARAMS['max_depth'] == 5 and r.EXTRATREES_PARAMS['max_iter'] == 1
    assert r.BALANCER_PARAMS['CDSMOTE']['n_clusters'] == 5 and r.BALANCER_PARAMS['SASMOTE']['visible_k'] == 16
    assert r.BALANCER_PARAMS['RADIUS_SMOTE']['radius'] == 0.092 and r.BALANCER_PARAMS['RADIUS_SMOTE']['radius_space'] == 'scaled_numeric_model_input'
    hp = r.COMMON_HPARAMS
    assert hp['batch_size'] == 2048 and hp['hidden_size'] == 128 and hp['dropout'] == 0.3 and hp['weight_decay'] == 1e-5
    assert hp['max_epochs'] == 50 and hp['early_stopping_patience'] == 5 and hp['lr'] == 1e-3 and hp['precision_policy'] == 'bf16_amp'
    assert hp['model_revision'] == 'recurrent_shared_phase_v2_4_prefixsafe_epoch50' and len(hp['phase_mask_bases']) == 4
    by = {row['pipeline_id']: row for row in r.build_pipeline_registry()}
    assert by['V13']['imputer_params']['max_iter'] == 3 and by['V9']['imputer_params']['n_estimators'] == 1
    assert by['V16']['balancer_params']['radius'] == 0.092 and by['V16']['balancer_params']['sampling_strategy_id'] == 'IR10_K10'
    assert by['V2']['balancer_params']['n_clusters'] == 5 and by['V2']['balancer_params']['max_expansion_per_class'] == 10
    assert r.ACCTEMPO_DEF['primary_s_san_version'] == 'v1' and r.ACCTEMPO_DEF['decision_status'].startswith('LOCKED 2026-10-05')
    assert 'decision_pending' not in r.ACCTEMPO_DEF and 's_cal' in r.ACCTEMPO_DEF['mandatory_columns']
    es = r.EXPERIMENT_SEEDS
    assert es['master_seeds'] == [42, 43, 44] and es['augmentation_policy'] == 'MATCH_MASTER_SEED' and es['s2_plan']['n_runs'] == 216
    assert es['role_seeds']['seed_preprocess'] == 20260922
    assert r.GRID_POLICY['status'].startswith('LOCKED') and r.GRID_POLICY['legacy_quarantine']['rule'].startswith('kept on the Volume')
    r.validate_release_alignment()
    assert r.LABEL_ARTIFACTS['CQ']['label_threshold_set'] == 'CQ_VECTOR_PROXIMITY_PRIMARY_V1'
    assert r.LABEL_ARTIFACTS['LO']['label_threshold_set'] == 'CATALOG_NORMALIZED_PRIMARY_V3_1__EXCLUDE_NO_SCORED_SIGNAL'
    assert r.SPLIT_REGISTRY['tasks']['CQ']['phase_version'] == 'wide_prefix_v2_2' and r.SPLIT_REGISTRY['tasks']['LO']['release_id'] == 'LO_V3_1'
    assert r.FEATURE_SOURCE['active'] == 'cumulative_phase_features_v2' and 'cumulative_phase_features_v1' in r.FEATURE_SOURCE['forbidden']
    assert 'augmentation_seed' in r.SPLIT_REGISTRY['run_manifest_required'] and 'model_revision' in r.SPLIT_REGISTRY['run_manifest_required']
    patch = next(m for m in r.MODEL_REGISTRY if m['model_name'] == 'PATCHTST')
    assert patch['hparam_config_id'] == 'HP_PATCHTST_CHANNEL_INDEPENDENT_v2'
    assert r.EXPERIMENT_SEEDS['augmentation_policy'] == 'MATCH_MASTER_SEED'
    regs = r.all_registries()
    lo = r.SPLIT_REGISTRY['tasks']['LO']
    shares = lo['derived_minority_shares_pct']
    for block, counts in lo['block_classes'].items():
        total = sum(counts.values())
        assert abs(shares[block]['c1_G'] - 100 * counts['c1'] / total) < 0.0006, block
        assert abs(shares[block]['c2_E'] - 100 * counts['c2'] / total) < 0.0006, block
    patchtst = [m for m in r.MODEL_REGISTRY if m['model_name'] == 'PATCHTST'][0]
    assert patchtst['channel_mixing'] is False and patchtst['model_revision'] == 'patchtst_channel_independent_v2_1_math_sdp'
    assert r.METRIC_DEF['small_subgroup_flag_implementation_note'].startswith('CLOSED')
    saved = r.LABEL_ARTIFACTS['CQ']['label_threshold_set']
    r.LABEL_ARTIFACTS['CQ']['label_threshold_set'] = 'PRIMARY'
    try:
        with pytest.raises(AssertionError):
            r.validate_release_alignment()
    finally:
        r.LABEL_ARTIFACTS['CQ']['label_threshold_set'] = saved


def test_energy_meter_degrades_to_null_without_nvml():
    with en.GpuEnergyMeter(stage='train') as m:
        pass
    r = m.result()
    if en.pynvml is None:
        assert r['energy_gpu_train_kwh'] is None and r['null_reason'] == 'TELEMETRY_UNAVAILABLE'
        assert r['energy_measurement_type'] == 'UNAVAILABLE'
    assert r['energy_boundary'] == 'GPU_ONLY'
    assert en.co2e_from_energy(None, 400, 'x')['null_reason'] == 'TELEMETRY_UNAVAILABLE'
    assert en.co2e_from_energy(1.5, None, None)['null_reason'] == 'NOT_COMPUTED'
    assert en.co2e_from_energy(1.5, 400.0, 'ci_vn_2025')['co2e_gpu_run_g'] == 600.0
    assert en.cost_basis_for_group([{'energy_measurement_type': 'MEASURED', 'energy_gpu_run_kwh': 0.1}] * 3) == 'ENERGY'
    assert en.cost_basis_for_group([{'energy_measurement_type': 'MEASURED', 'energy_gpu_run_kwh': 0.1}, {'energy_measurement_type': 'UNAVAILABLE'}]) == 'TIME'


def test_model_registry_row_of_the_foundation_tier(tmp_path):
    r = registries
    names = [m['model_name'] for m in r.MODEL_REGISTRY]
    assert 'MANTIS_V2' in names and not any(n.startswith('MOMENT') for n in names)
    f3 = [m for m in r.MODEL_REGISTRY if m['model_tier'] == 'F3_TS_FOUNDATION']
    assert len(f3) == 1
    m = f3[0]
    assert m['variant_role'] == 'EXPLORATORY' and m['is_pretrained'] == 1 and m['finetune_mode'] == 'LINEAR_PROBE' and m['encoder_frozen'] == 1
    assert m['pretrained_repo'] == 'paris-noah/MantisV2' and m['pretrained_revision'] == '8f6ca35cb54ab14b120618943c6fca5ddf5a76a6'
    assert m['library'] == 'mantis-tsfm==1.1.0' and m['return_transf_layer'] == 2 and m['output_token'] == 'combined'
    assert m['channel_adapter']['n_components'] == 8 and m['channel_adapter']['fit_rows'] == 'REAL_TRAIN_ROWS_ONLY'
    assert m['param_count_backbone_total'] == 4188672 and m['param_count_backbone_used'] == 2214144
    assert m['model_revision'] == 'mantisv2_frozen_linear_probe_v1_pca8_interp512' and m['model_revision'] != r.MODEL_REVISION
    assert 'encoder fingerprint' in m['embedding_cache']['key'] and 'stops the run' in m['embedding_cache']['reuse_rule']
    assert m['weight_loading'].startswith('strict') and m['channel_adapter']['fit_order'].startswith('rows sorted by row id')
    assert 'replicated exactly' in m['interp_constant_rows']
    assert m['selection_metric'] == 'MEAN_PHASE_MACRO_F1' and m['batch_size'] == 2048 and m['lr'] == 1e-3
    regs = r.all_registries()
    exported = [x['model_name'] for x in regs['model_registry']]
    assert 'MANTIS_V2' in exported and 'MOMENT_SMALL' not in exported
    man = r.write_registries(str(tmp_path))
    with open(tmp_path / 'model_registry.json', encoding='utf-8') as f:
        assert [x for x in json.load(f) if x['model_name'] == 'MANTIS_V2'][0]['input_encoding'] == 'PCA8_PER_PHASE_THEN_LINEAR_RESIZE_512_v1'


def test_package_names_no_publication_venue(tmp_path):
    """Decision 73: registries.py, README.md and the export hold no name of a journal, of its template or of its submission system."""
    import pathlib
    import re
    import tempo_fix.registries as r
    acr = ['TO' + 'IS', 'TI' + 'ST']
    pat = re.compile(r'(?<![A-Za-z])(?:' + '|'.join(acr) + r')(?![A-Za-z])|Transactions' + r' on (?:Information|Intelligent)|dl\.acm' + r'\.org|(?<![A-Za-z])A' + r'CM(?![A-Za-z])|acm' + 'art|acm' + 'small|'
                     r'[Ii]nformation[- ][Rr]etrieval|Manuscript' + ' Central|Scholar' + 'One')
    pkg = pathlib.Path(r.__file__).parent
    r.write_registries(str(tmp_path))
    files = [pkg / 'registries.py', pkg / 'README.md'] + sorted(p for p in pathlib.Path(tmp_path).iterdir() if p.is_file())
    assert len(files) > 20
    hits = {p.name: sorted(set(m.group(0) for m in pat.finditer(p.read_text(encoding='utf-8')))) for p in files}
    assert {k: v for k, v in hits.items() if v} == {}


def test_package_carries_no_storage_identifier():
    """Decision 74: no storage folder or file identifier and no storage link in any text file of the package."""
    import re
    from pathlib import Path
    root = Path(registries.__file__).resolve().parent
    pat = re.compile(r"(?<![A-Za-z0-9_-])1[A-Za-z0-9_-]{32}(?![A-Za-z0-9_-])")
    link = re.compile(r"drive\.google\.com|docs\.google\.com|--drive-root-folder-id")
    files = [p for p in root.rglob('*') if p.is_file() and p.suffix in ('.py', '.md', '.json', '.yaml', '.txt', '.patch', '.csv') and '__pycache__' not in p.parts]
    assert len(files) > 40
    bad = []
    for p in files:
        text = p.read_text(encoding='utf-8', errors='ignore')
        hits = [m.group(0) for m in pat.finditer(text) if any(ch.islower() for ch in m.group(0)) and any(ch.isupper() for ch in m.group(0))]
        if p.name != 'test_seeds_registries_energy.py' and link.search(text):
            hits.append('storage link')
        if hits:
            bad.append((p.name, len(hits)))
    assert not bad, bad


def test_patchtst_protocol_objectives_and_constants_read_by_the_analysis_package():
    r = registries
    patch = next(m for m in r.MODEL_REGISTRY if m['model_name'] == 'PATCHTST')
    assert patch['optimisation_protocol'] == {'protocol_id': 'HP_PATCHTST_CHANNEL_INDEPENDENT_v2', 'learning_rate': 1e-3, 'warmup_epochs': 0,
                                              'gradient_clip_norm': None, 'run_purpose': 'PRIMARY_GRID'}
    assert patch['optimisation_protocol']['protocol_id'] == patch['hparam_config_id']
    obj = r.METRIC_DEF['objectives_v1_3']
    assert obj['default_objective'] == 'PAPER_COMPOSITE_CAL' and obj['sensitivity_objective'] == 'META_PRIMARY_M3_V1'
    assert r.ACCTEMPO_DEF['alpha'] == 0.6 and r.ACCTEMPO_DEF['beta'] == 0.4 and r.ACCTEMPO_DEF['acctempo_eps_floor'] == 1e-3
    assert r.REC_RULE['rec_eps'] == 0.005 and r.REC_RULE['utility_lambda_grid'] == [0, 0.01, 0.02, 0.05]


def test_registries_state_what_is_in_force_and_the_stored_export_is_theirs(tmp_path):
    r = registries
    names = ['release_specs', 'feature_source', 'pipeline_registry', 'model_registry', 'metric_def', 's_san_formula', 'acctempo_def',
             'experiment_seeds', 'grid_policy', 'rec_rule', 'label_artifacts', 'split_registry', 'sampling_strategy']
    regs = r.all_registries()
    assert list(regs) == names and r.REGISTRY_REVISION == 'registries_v1_0'
    dated = re.compile(r'20(?:25|26)[-_]?(?:0[1-9]|1[0-2])[-_]?[0-3][0-9]')

    def keys(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                yield str(k)
                yield from keys(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                yield from keys(v)

    assert [k for k in keys(regs) if dated.search(k)] == []
    man = r.write_registries(str(tmp_path))
    here = pathlib.Path(r.__file__).resolve().parent / 'examples' / 'registries_v1.6'
    assert json.loads((here / 'registry_manifest.json').read_text(encoding='utf-8')) == man
    assert sorted(p.name for p in here.iterdir()) == sorted([n + ext for n in names for ext in ('.json', '.yaml')] + ['registry_manifest.json'])
    for n in names:
        assert (here / (n + '.json')).read_bytes() == (tmp_path / (n + '.json')).read_bytes(), n
