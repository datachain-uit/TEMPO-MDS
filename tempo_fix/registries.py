# -*- coding: utf-8 -*-
"""L0 registries of the temporal meta-dataset (design document, §2.3, §2.4, §5.5, §5.6, §6.10, §6.11, §12.3).

Each registry is a plain dict serialisable to YAML/JSON; ``write_registries`` writes them together
with a sha256 manifest so that a run manifest can reference exact versions. Change the values here,
never inside experiment code.

This file is the tested reference copy of the registries. ``LO/registries.py`` is the registry of the experiment
code: it takes its parameter values from ``release_core/runtime_config.py`` and ``release_core/contracts.py``, and
the audit and report tools of the repository read it.

Source tags in the texts: [PLAN §k] is the design document of the meta-dataset (v1.6); [CL §k] is the closing
report of the split; [LO §k], [V3 §k], [V3.1 §k] and [V3.1.2 §k] are the reports on the LO label; [DEC §k] is
the decision response and [RESP] the response to the code review; [R1_C9] is the runtime evidence on the feature
source; [RT] is release_core/runtime_config.py and [SEEDS] is modal_jobs/model_app.py with LO/seeds.py of this
repository.
"decision N" and "check N" are the numbered items of the decision log of the project. The documents and the log
are not part of this repository.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

from .seeds import (sha256_of, SEED_PREPROCESS, SEED_PREPROCESS_PLAN_V1_6, MASTER_SEEDS, AUGMENTATION_SEED_POLICY)

REGISTRY_REVISION = 'registries_v1_0'

# ---------------------------------------------------------------------------------------------
# Release identities (release_core/contracts.RELEASE_SPECS @ dff9a3f). Every worker validates the uploaded
# release_manifest.json against these strings; the registry must use the same strings, not paraphrases.
# ---------------------------------------------------------------------------------------------
RELEASE_SPECS = {
    'CQ_V2_2': {'task': 'CQ', 'input_dir': 'CQ_v2_2', 'split_version': 'v2_2', 'phase_version': 'wide_prefix_v2_2',
                'phase_views_dir': 'phase_views_v2_2', 'test_prefix_views_dir': 'test_prefix_views_v2_2',
                'split_registry_id': 'split_registry_v2_2_overlap_audit_v1_r2',
                'label_rule_version': 'cq_vector_proximity_v1_zero_activity_policy',
                'label_threshold_set': 'CQ_VECTOR_PROXIMITY_PRIMARY_V1'},
    'LO_V3_1': {'task': 'LO', 'input_dir': 'LO_v3_1', 'split_version': 'v3_1', 'phase_version': 'wide_prefix_v3_1',
                'phase_views_dir': 'phase_views_v3_1_scored_signal_excluded',
                'test_prefix_views_dir': 'test_prefix_views_v3_1_scored_signal_excluded',
                'split_registry_id': 'split_registry_v3_1_scored_signal_excluded_overlap_audit_v1',
                'label_rule_version': 'lo_final_score_catalog_normalized_v3_1',
                'label_threshold_set': 'CATALOG_NORMALIZED_PRIMARY_V3_1__EXCLUDE_NO_SCORED_SIGNAL'},
}
FEATURE_SOURCE = {
    'active': 'cumulative_phase_features_v2',
    'grain': 'wide_prefix: exactly one row per enrollment_id with cumulative P1-P4 column blocks (analytical_unit = enrollment_id, '
             '11,807,090 rows); materializers raise if exact duplicates are collapsed on this source',
    'forbidden': {'cumulative_phase_features_v1': 'two exact copies of every row (23,614,180 -> 11,807,090 after '
                                                  'dedupe) [R1_C9]'},
}

# ---------------------------------------------------------------------------------------------
# Pipeline registry V0–V16 (PLAN Table 7 / Table 14)
# ---------------------------------------------------------------------------------------------
IMPUTERS = [('NONE', 'V0'), ('MEDIAN', 'V1'), ('MEAN', 'V5'), ('EXTRATREES', 'V9'), ('MICE', 'V13')]
BALANCERS = ['NONE', 'CDSMOTE', 'SASMOTE', 'RADIUS_SMOTE']
IMPUTER_FAMILY = {'NONE': 'NONE', 'MEDIAN': 'UNIVARIATE', 'MEAN': 'UNIVARIATE',
                  'EXTRATREES': 'MULTIVARIATE_MODEL', 'MICE': 'MULTIVARIATE_MODEL'}

V0_FILL_RULE = {
    'rule_id': 'ZERO_RAW_PRE_TRANSFORM',
    'fill_value': 0.0,
    'fill_space': 'RAW',                      # RAW | POST_LOG | POST_SCALE
    'applies_to': 'OBSERVED_MISSING_ONLY',
    'future_unavailable': {'fill_value': 0.0, 'mask': 'M_available=0'},
    'note': 'Filled before log transform and RobustScaler; carries "no activity" semantics for counts; '
            'M_missing=1 keeps the cell distinguishable from a real zero.',
}
SAMPLING_STRATEGY = {
    # Decided 2026-09-27 (Phuong_an_sampling_strategy.docx): IR target with a per-class expansion cap.
    'primary': {'sampling_strategy_id': 'IR10_K10', 'type': 'IR_TARGET_WITH_CAP', 'ir_target': 10, 'max_expansion_per_class': 10,
                'rule': 'n_target_c = min(max(n_c, ceil(n_max / ir_target)), max_expansion_per_class * n_c); majority never undersampled',
                'decided_on': '2026-09-27', 'basis': 'Phuong_an_sampling_strategy.docx; tempo_fix.sampling.plan_targets'},
    'sensitivity': [
        {'sampling_strategy_id': 'IR5_K20', 'type': 'IR_TARGET_WITH_CAP', 'ir_target': 5, 'max_expansion_per_class': 20},
        {'sampling_strategy_id': 'IR20_K5', 'type': 'IR_TARGET_WITH_CAP', 'ir_target': 20, 'max_expansion_per_class': 5},
    ],
    # Targets are always recomputed from the real TRAIN pool of the window (sampling.targets_from_registry);
    # the counts below are the reference values used in the plan text and in the sampling note.
    'reference_train_pools': {
        'CQ': {'W1': {'c0': 1576716, 'c1': 19394, 'c2': 13166}, 'source': '[CL §7.5] CQ W1 train (block A), release V1 population 2,684,090'},
        'LO': {'W1': {'c0': 1782182, 'c1': 4720, 'c2': 655}, 'W2': {'c0': 1936554, 'c1': 5777, 'c2': 1907},
               'W3': {'c0': 2338176, 'c1': 5823, 'c2': 1925},
               'source': '[V3.1 §6.1] LO train pools under lo_final_score_catalog_normalized_v3_1 (c1, c2 identical '
                         'to V3; c0 smaller by the excluded courses)'},
    },
    'v3_consequence': 'Under LO V3.1 the max_expansion_per_class = 10 cap binds for c1 and c2 in every window: '
                      'post-sampling IR is 37.8/272.1 (W1), 33.5/101.5 (W2), 40.2/121.5 (W3) for c1/c2 instead of '
                      'approaching ir_target [V3.1 §6.1]. The reason for the cap (synthetic share <= 90% of a class) '
                      'is unchanged, so the primary scheme is kept.',
    'status': 'PRIMARY_CONFIRMED 2026-10-01 [V3.1 §6]',
}
# Values below are the executable contract of release_core/runtime_config.py @ dff9a3f [RT]; they supersede the
# PLAN v1.6 starting values (MICE max_iter 10; ExtraTrees 100 trees; k_neighbors 5; radius_quantile 0.5).
MICE_PARAMS = {'max_iter': 3, 'tol': 1e-3, 'fit_sample_rows': 1000000, 'initial_strategy': 'constant', 'fill_value': 0.0,
               'sample_posterior': False,
               'internal_scaler': 'RobustScaler(train_only, inverse_transform_before_output)',
               'sparse_predictor_fallback': 'train_median (0 if all missing)',
               'report': 'trpool_post_fallback_rate',
               'fit_sample_rule': 'IterativeImputer fitted on a seeded sample of at most 1,000,000 TRAIN rows (seed_preprocess), '
                                  'then transform applied to every row; locked for the whole grid [RESP]',
               'source': '[RT] MICE; supersedes PLAN v1.6 max_iter 10 / constant_zero_first_round_only'}
EXTRATREES_PARAMS = {'n_estimators': 1, 'max_depth': 5, 'max_iter': 1, 'n_jobs': -1, 'initial_strategy': 'median',
                     'source': '[RT] EXTRA_TREES = TEMPO extra-trees light baseline; supersedes PLAN v1.6 100 trees / depth None'}
BALANCER_PARAMS = {
    'CDSMOTE': {'n_clusters': 5, 'within_cluster_interpolation': True,
                'source': '[RT] BALANCERS.CDSMOTE; k-means clusters of the minority class, interpolation inside a cluster'},
    'SASMOTE': {'visible_k': 16, 'max_inspectors': 4, 'inspector_trees': 16, 'inspector_n_jobs': 8, 'uncertainty_threshold': 0.5,
                'candidate_batch_size': 262144, 'max_candidate_rounds': 32,
                'neighbour_rule': 'n_neighbors = min(visible_k, n_minority - 1)',
                'source': '[RT] BALANCERS.SASMOTE'},
    'RADIUS_SMOTE': {'radius': 0.092, 'radius_space': 'scaled_numeric_model_input',
                     'fallback_audit': 'fallback_nearest_neighbour_rate recorded per run; > 0.50 raises a warning in '
                                       'the ledger (radius too small for that class)',
                     'source': '[RT] BALANCERS.RADIUS_SMOTE; supersedes PLAN v1.6 radius_quantile 0.5'},
}


def build_pipeline_registry(sampling: Dict = SAMPLING_STRATEGY['primary']) -> List[Dict]:
    rows = []
    vid = 0
    for imp, imp_only in IMPUTERS:
        for bal in BALANCERS:
            if imp == 'NONE' and bal != 'NONE':
                continue                       # SMOTE needs NaN-free data (PLAN §2.3)
            pid = f'V{vid}'
            name = 'V0-Raw' if pid == 'V0' else f'{pid}-' + '-'.join(
                x for x in (imp.title().replace('Extratrees', 'ExtraTrees').replace('Mice', 'MICE'),
                            {'NONE': '', 'CDSMOTE': 'CDSMOTE', 'SASMOTE': 'SASMOTE', 'RADIUS_SMOTE': 'RadiusSMOTE'}[bal]) if x)
            imputer_params = {'NONE': V0_FILL_RULE, 'MEDIAN': {'strategy': 'median'}, 'MEAN': {'strategy': 'mean'},
                              'EXTRATREES': EXTRATREES_PARAMS, 'MICE': MICE_PARAMS}[imp]
            balancer_params = None if bal == 'NONE' else {**BALANCER_PARAMS[bal], **sampling}
            row = {
                'pipeline_id': pid, 'pipeline_name': name, 'imputer': imp, 'balancer': bal,
                'imputer_family': IMPUTER_FAMILY[imp], 'balancer_family': 'NONE' if bal == 'NONE' else 'SMOTE_VARIANT',
                'is_no_intervention': int(pid == 'V0'), 'has_imputation': int(imp != 'NONE'), 'has_balancing': int(bal != 'NONE'),
                # N10 (author decision 2026-10-24): a pipeline without balancer is its own imputer-only reference, so that
                # delta_imp = delta and delta_bal = 0 for V1/V5/V9/V13
                'before_ref': 'V0', 'imputer_only_ref': pid if bal == 'NONE' else imp_only,
                'fit_scope': 'TRAIN_POOLED_P1_P4', 'impute_scope': 'OBSERVED_MISSING_ONLY',
                'v0_fill_rule': V0_FILL_RULE['rule_id'], 'seed_preprocess': SEED_PREPROCESS,
                'synthetic_phase_rule': 'SAME_PHASE_ONLY', 'synthetic_mask_rule': 'INTERSECTION_OF_PARENTS',
                'sampling_strategy_id': None if bal == 'NONE' else sampling['sampling_strategy_id'],
                'imputer_params': imputer_params, 'balancer_params': balancer_params,
            }
            row['imputer_params_hash'] = sha256_of(imputer_params)
            row['balancer_params_hash'] = sha256_of(balancer_params) if balancer_params else None
            rows.append(row)
            vid += 1
    assert vid == 17, vid
    return rows


def validate_pipeline_registry(rows: List[Dict]) -> None:
    ids = [r['pipeline_id'] for r in rows]
    assert ids == [f'V{i}' for i in range(17)], ids
    by = {r['pipeline_id']: r for r in rows}
    # PLAN Table 14 mapping with the N10 correction of 2026-10-24 (imp(a) = a for imputation-only pipelines)
    expect = {'V2': 'V1', 'V3': 'V1', 'V4': 'V1', 'V6': 'V5', 'V7': 'V5', 'V8': 'V5', 'V10': 'V9', 'V11': 'V9',
              'V12': 'V9', 'V14': 'V13', 'V15': 'V13', 'V16': 'V13', 'V1': 'V1', 'V5': 'V5', 'V9': 'V9', 'V13': 'V13', 'V0': 'V0'}
    for k, v in expect.items():
        assert by[k]['imputer_only_ref'] == v, (k, by[k]['imputer_only_ref'], v)


# ---------------------------------------------------------------------------------------------
# Model registry (PLAN Table 8, §2.4; v1.6: selection metric, mandatory channels)
# ---------------------------------------------------------------------------------------------
INPUT_CHANNELS = ['X', 'M_missing', 'M_available', 'delta_t', 'phase_id', 'observed_length']
PHASE_MASK_BASES = ('phase_available', 'video_observed_mask', 'problem_observed_mask', 'comment_observed_mask')
MODEL_REVISION = 'recurrent_shared_phase_v2_4_prefixsafe_epoch50'
COMMON_HPARAMS = {'hparam_config_id': 'HP_RNN_FAMILY_v1', 'loss_name': 'cross_entropy', 'class_weighting': 'NONE',
                  # values of release_core/runtime_config.MODEL @ dff9a3f [RT]; PLAN v1.6 batch_size 256 superseded
                  'lr': 1e-3, 'weight_decay': 1e-5, 'batch_size': 2048, 'max_epochs': 50, 'early_stopping_patience': 5,
                  'hidden_size': 128, 'num_layers': 1, 'dropout': 0.3, 'dataloader_workers': 4,
                  'precision_policy': 'bf16_amp', 'amp_dtype': 'bfloat16', 'logits_loss_dtype': 'float32', 'gpu_type': 'L4',
                  'selection_metric': 'MEAN_PHASE_MACRO_F1', 'selection_tiebreak': 'MEAN_PHASE_CROSS_ENTROPY_MIN',
                  'selection_log': ['selection_margin', 'selected_epoch', 'n_checkpoints_within_margin'],
                  'training_sequence': 'P1_P2_P3_P4 (one model per cell, checkpoint shared by the four phases)',
                  'determinism': 'torch.use_deterministic_algorithms(True) with CUBLAS_WORKSPACE_CONFIG=:4096:8 set before the '
                                 'first CUDA call; acceptance = two runs of the V0 W1 L4 pilot with identical metrics [RESP]',
                  'model_revision': MODEL_REVISION,
                  'phase_mask_bases': list(PHASE_MASK_BASES),
                  'phase_mask_rule': 'phase_available and the *_observed_mask columns enter as per-timestep dynamic channels, '
                                     'never as static features, so a prefix P_k carries no information about phases > k',
                  'bidirectional_prefix_rule': 'BiLSTM output at step k is recomputed from the prefix 1..k only (one backward pass '
                                               'per prefix); the plain forward LSTM/GRU/RNN need no recomputation'}
MODEL_REGISTRY = [
    {'model_name': 'CQ_PARTIAL_TRIAD', 'model_tier': 'F0_REFERENCE', 'model_family': 'DETERMINISTIC', 'variant_role': 'REFERENCE', 'task': 'CQ'},
    {'model_name': 'LO_HEURISTIC_PROGRESS_GRADE', 'model_tier': 'F0_REFERENCE', 'model_family': 'DETERMINISTIC', 'variant_role': 'REFERENCE', 'task': 'LO'},
    {'model_name': 'RNN', 'model_tier': 'F1_RECURRENT', 'model_family': 'RNN', 'variant_role': 'PRIMARY'},
    {'model_name': 'LSTM', 'model_tier': 'F1_RECURRENT', 'model_family': 'LSTM', 'variant_role': 'PRIMARY'},
    {'model_name': 'GRU', 'model_tier': 'F1_RECURRENT', 'model_family': 'GRU', 'variant_role': 'ROBUSTNESS'},
    {'model_name': 'BILSTM', 'model_tier': 'F1_RECURRENT', 'model_family': 'LSTM', 'variant_role': 'ROBUSTNESS'},
    {'model_name': 'PATCHTST', 'model_tier': 'F2_TS_TRANSFORMER', 'model_family': 'PATCHTST', 'variant_role': 'PRIMARY',
     'max_seq_len': 4, 'patch_len': 2, 'patch_stride': 1, 'transformer_layers': 2, 'attention_heads': 4, 'd_model': 128, 'dim_feedforward': 512,
     'channel_mixing': False, 'channel_aggregation': 'flatten_after_shared_encoder', 'hparam_config_id': 'HP_PATCHTST_CHANNEL_INDEPENDENT_v2',
     'optimisation_protocol': {'protocol_id': 'HP_PATCHTST_CHANNEL_INDEPENDENT_v2', 'learning_rate': 1e-3,
                               'warmup_epochs': 0, 'gradient_clip_norm': None, 'run_purpose': 'PRIMARY_GRID'},
     'model_revision': 'patchtst_channel_independent_v2_1_math_sdp',
     'attention_backend': 'math SDP scoped to the encoder call with torch.nn.attention.sdpa_kernel (b5f55fe); fused flash/mem-efficient '
                          'kernels reject B x C sequences (CQ: 274 channels)',
     'memory_note': 'B x C = 2048 x 274 sequences with four prefix passes do not fit a 24 GB L4 for training; the '
                    'team piloted with batch 512; gradient accumulation 4 x 512 (review patch 2026-10-13b, adopted '
                    'in 265415d) keeps the registered 2048-row optimiser step (decision 14)',
     'optimisation_batch_size': 2048, 'micro_batch_size': 512, 'accumulation_steps': 4,
     'implementation_note': 'CD3 @ c2856d2 (decision 12, option (a)): every dynamic channel is patched as [values, validity] with a '
                            'projection and Transformer shared across channels (B x C sequences of 1..3 patch tokens), learned position '
                            'embedding, mean over tokens, then the C post-encoder embeddings are concatenated with the static branch '
                            'in a linear head (C x 128 + static inputs; CQ: 274 x 128 = 35,072). Verified 2026-10-12/13: prefix logits '
                            'identical from truncated and full inputs, P3/P4 perturbation leaves P1/P2 unchanged, encodings of channels '
                            '1..C-1 unchanged when channel 0 changes, training converges; the channel-mixing v1 token is superseded'},
    {'model_name': 'MANTIS_V2', 'model_tier': 'F3_TS_FOUNDATION', 'model_family': 'MANTIS', 'variant_role': 'EXPLORATORY', 'is_pretrained': 1,
     'finetune_mode': 'LINEAR_PROBE', 'encoder_frozen': 1, 'pretrained_repo': 'paris-noah/MantisV2',
     'pretrained_revision': '8f6ca35cb54ab14b120618943c6fca5ddf5a76a6',
     'pretrained_revision_note': 'Hugging Face API read on 2026-11-06 (lastModified 2026-08-21T09:56:46Z, card licence apache-2.0, safetensors '
                                 '4,188,690 values); the pilot re-reads the sha and records the snapshot file sha256 (check 37 (a))',
     'library': 'mantis-tsfm==1.1.0', 'library_revision': 'mantis-tsfm 1.1.0, wheel sha256 accdaf2e44d263b23913fc914e00d5d0d37d41d70590ba34d70883f21b40a55f',
     'licence': 'Apache-2.0 (PyPI package; model-card metadata at the pinned revision)',
     'pretraining_data': 'synthetic only (CauKer, 2 million series), so no overlap with MOOCCubeX is possible',
     'references': ['Feofanov et al., Mantis: Lightweight Foundation Model for Time Series Classification, ICML 2026, PMLR 306:30692-30719',
                    'Feofanov et al., MantisV2, arXiv:2602.17868 (2026)'],
     'param_count_backbone_total': 4188672, 'param_count_backbone_used': 2214144, 'return_transf_layer': 2, 'output_token': 'combined',
     'embedding_dim_per_series': 512, 'num_patches': 32, 'interp_len': 512, 'interp_mode': 'linear', 'interp_align_corners': False,
     'interp_constant_rows': 'a component whose k values are all equal is replicated exactly instead of interpolated (keeps the '
                             'constant-series guard exact on kernels that compute w0 x0 + w1 x1, such as CUDA)',
     'input_encoding': 'PCA8_PER_PHASE_THEN_LINEAR_RESIZE_512_v1',
     'channel_adapter': {'method': 'PCA_ACROSS_CHANNELS', 'n_components': 8, 'standardize': True, 'fit_rows': 'REAL_TRAIN_ROWS_ONLY',
                         'fit_vectors': 'every phase step of the selected rows (P1..P4 pooled)', 'sample_rows_max': 1000000,
                         'sample_seed': 20260922, 'solver': 'eigh of the float64 covariance of standardised channels',
                         'sign_rule': 'largest absolute loading of every component is positive (ties: lowest channel index)',
                         'fit_order': 'rows sorted by row id before sampling and accumulation (independent of the frame order); '
                                      'sha256 of the fitted rows stored with the adapter and checked by later imputer-only cells'},
     'constant_series_rtol': 1e-6,
     'constant_series_guard': 'instance normalisation returns exact zeros when std <= 1e-6 * (|mean| + 1e-6) over the resized series (rule '
                              'of MOMENT revision v2_1); bit-identical to the official expression otherwise; measured without the guard on '
                              'CPU: pseudo-signal 0.0015 for a constant 0.1 and 0.046 for a constant 3.3',
     'embedding_reduction': 'concatenate the 8 component embeddings (8 x 512 = 4096 values per row and prefix)',
     'head_inputs': ['standardised MantisV2 embeddings (4096)', 'standardised static block', 'phase one-hot (4)'],
     'head': 'Dropout(0.3) + Linear(4096 + static_dim + 4 -> 3); one head for P1..P4',
     'embedding_cache': {'level_A': 'per (task, window, imputer pipeline, adapter digest): REAL_TRAIN, VALIDATION, TEST',
                         'level_B': 'per (task, window, balanced pipeline, master seed): synthetic TRAIN rows only',
                         'fallback': 'CELL_TRAIN when the real rows of a balanced cell differ from the imputer-only TRAIN (ids or input sha256)',
                         'dtype': 'float16',
                         'key': 'adapter digest + encoder fingerprint (sha256 of the truncated backbone weights, encoding settings, '
                                'precision, microbatch, device)',
                         'reuse_rule': 'every entry (level A, level B, CELL_TRAIN) is reused only when ids and the sha256 of its input '
                                       'tensor match; an existing entry built from other rows stops the run'},
     'weight_loading': 'strict key-by-key load of the pinned snapshot (state dict 4,188,690 values); run_cell refuses a '
                       'random-weight backbone',
     'microbatch_sequences': 4096, 'attention_backend': 'MATH (scoped torch.nn.attention.sdpa_kernel)',
     'backbone_precision': 'bf16 autocast on CUDA; embeddings stored as float16; head in fp32',
     'model_revision': 'mantisv2_frozen_linear_probe_v1_pca8_interp512', 'hparam_config_id': 'HP_MANTISV2_FROZEN_LINEAR_PROBE_v1_pca8',
     'max_seq_len': 4, 'patch_len': 16, 'patch_stride': 16,
     'implementation': 'package f3_mantis of this repository (every cache entry verified by ids and input sha256 and '
                       'keyed by the encoder fingerprint, strict weight loading, random-weight backbone refused, '
                       'adapter keyed by task/window/imputer and fitted in row-id order, channel layout checked, '
                       'equal phase values replicated before resizing); integrated in model/architectures.py, '
                       'model/config.py, CQ|LO/model/mantis_v2/config.py and LO/registries.py',
     'replaces': 'MOMENT_SMALL (exploratory) and MOMENT_BASE (deferred), decision 37 of 2026-11-06'},
]
for _m in MODEL_REGISTRY:
    if _m['model_tier'] != 'F0_REFERENCE':
        # Shared training contract for every learned model; a row's own values (model_revision, patch/encoder
        # parameters of F2/F3) take precedence over the F1 defaults in COMMON_HPARAMS. The six-channel loader of
        # PLAN v1.6 §2.4 is realised by the common tensor of model/data.py (numeric channels, four per-step mask
        # bases, missing__ indicators under V0, phase_id fraction and delta_t), shared by F1, F2 and F3.
        defaults = {'input_channels': INPUT_CHANNELS, 'uses_mask_channels': 1, 'uses_delta_t': 1, 'uses_phase_id': 1,
                    'uses_observed_length': 1, 'identifier_embeddings': 0, **COMMON_HPARAMS}
        _m.update({k: v for k, v in defaults.items() if k not in _m})

# ---------------------------------------------------------------------------------------------
# Metric, sanity, AccTEMPO and recommendation definitions
# ---------------------------------------------------------------------------------------------
METRIC_DEF = {
    'metric_def_version': 'metric_def_v1.3',
    'objectives_v1_3': {
        'names': {'acctempo_m3': 'AccTEMPO_M3 (S_san+ v1): primary composite of the registry of the meta-dataset, '
                                 'kept as the sensitivity objective of every paper test',
                  'acctempo_m3_cal': 'AccTEMPO_M3^(cal) = clip(S_perf, 1e-3)^0.6 x clip(S_san+ v2, 1e-3)^0.4 (S_san+ v2: s_cal '
                                     'replaces s_ent); exporter column acctempo_m4 (5b14052); the composite objective of the paper'},
        'objectives': {'PAPER_COMPOSITE_CAL': 'acctempo_m3_cal', 'PAPER_PERF_AXIS': 's_perf',
                       'META_PRIMARY_M3_V1': 'acctempo_m3', 'SECONDARY_MACRO_F1': 'macro_f1'},
        'default_objective': 'PAPER_COMPOSITE_CAL',
        'hypothesis_objectives': {'H1': 'PAPER_COMPOSITE_CAL', 'H2': 'PAPER_COMPOSITE_CAL', 'H3': 'PAPER_COMPOSITE_CAL',
                                  'H4': 'PAPER_COMPOSITE_CAL', 'H5': 'PAPER_COMPOSITE_CAL', 'H6': 'PAPER_COMPOSITE_CAL',
                                  'H7': 'PAPER_COMPOSITE_CAL vs SECONDARY_MACRO_F1', 'H8': 'PAPER_COMPOSITE_CAL'},
        'sensitivity_objective': 'META_PRIMARY_M3_V1',
        'trend_and_ranking_rule': 'phase trends (P1 -> P4) and family or pipeline rankings in the paper are read on S_perf, macro-F1 '
                                  'and balanced accuracy; both composites are printed next to them; neither composite carries a W2 '
                                  'trend (s_leak of the V0 parent falls 0.232 -> 0.019 on CQ TEST W2)',
        'disclosure': 'the Method section states that the calibration composite was adopted in the design document '
                      'of the comparison, after the base-layer results of one seed of the recurrent tier had been '
                      'inspected and before any selection strategy was scored; the meta-dataset keeps v1 as the '
                      'primary composite of the registry',
        'code_mirror': 'metamodel.contracts.OBJECTIVES / HYPOTHESIS_OBJECTIVES / SENSITIVITY_OBJECTIVE use the same '
                       'names; CQ/registries.CQ_METRIC_AND_QA23_POLICY (5b14052) records the same rule for the team; '
                       'metrics_core computes acctempo_m3 only (M3^(cal) is derived in the exporters)',
    },
    'class_index': {'CQ': {'c0': 'W', 'c1': 'A', 'c2': 'G'}, 'LO': {'c0': 'ID', 'c1': 'G', 'c2': 'E'}},
    'risk_class': 'c0',
    'majority_class': {'CQ': 'c0', 'LO': 'c0'},   # both tasks: the risk class is the majority class ([CL §7.5], [V3 §6])
    'macro_policy': 'FIXED_K_CLASSES',       # macro averages over all K classes (absent class -> NULL/CLASS_ABSENT)
    'zero_division': 'NULL',
    'macro_policy_implementation': 'metrics_core/evaluation.py computes macro_f1 with labels=CLASS_IDS and '
                                   'zero_division=0: an absent class contributes F1 = 0 instead of NULL, so a '
                                   '3-class macro-F1 on a slice without one class is capped at 0.667; per-class '
                                   'metrics do return None for an absent class. Main TEST cells have every class '
                                   'present; slices (UNSEEN_COURSE in LO W1, STRICT/OVERLAP x phase) may not, and '
                                   'there the value of the code (F1 = 0 for the absent class) differs from the rule '
                                   'of this registry (NULL)',
    'core_metrics': ['acctempo_m3', 's_perf', 'macro_f1', 'balanced_acc', 'mcc', 'kappa', 'pr_auc_macro', 'gmean'],
    'extended_metrics': ['accuracy', 'weighted_f1', 'roc_auc_macro_ovr', 'log_loss', 'brier', 'ece'],
    'ece_bins': 15, 'ece_type': 'top_label', 'probability_clip': 1e-12, 'prob_sum_tolerance': 1e-4,
    'per_class': ['precision', 'recall', 'specificity', 'f1', 'gmean', 'ap', 'support', 'predicted_count'],
    'bootstrap': {'B': 2000, 'unit': 'ENROLLMENT', 'ci': 0.95},
    # --- support and uncertainty policy locked 30/09/2026 ([CL §6], [V3 §6]; thresholds from Danh_gia_Split_V2.2_closure) ---
    'support_flags': {
        'small_support_flag': {'rule': 'n_support < 400', 'granularity': 'cell = (task, window, phase, eval_split, subgroup, class); '
                               'applies to the TEMPORAL STRICT/OVERLAP slice and to every mandatory subgroup',
                               'rationale': '95% CI of a proportion near 0.5 wider than +/-5 points',
                               'effect': 'per-class metrics kept, always reported with bootstrap CI; never used alone as pipeline evidence'},
        'small_subgroup_flag': {'rule': 'n_g < 30 or any class support < 5', 'source': '[PLAN §2.5]', 'kept_separately': True},
        'class_absent': {'rule': 'per-class metrics NULL with null_reason = CLASS_ABSENT; never 0 or interpolated'},
    },
    'pipeline_comparison': {'rule': 'paired_bootstrap_delta, B = 2000, unit ENROLLMENT; mandatory for every LO W2/W3 cell and '
                                    'for every cell with small_support_flag = 1'},
    # --- v1.2 additions locked 01/10/2026 [V3.1.2 §15.2] ---
    'probability_metrics_for_exploratory_windows': {
        'rule': 'log_loss and pr_auc_macro reported next to macro_f1 in every window whose minority cells all carry '
                'small_support_flag = 1 (currently LO W2); pr_auc_macro is NULL with null_reason = CLASS_ABSENT when a class is absent',
        'applies_to': {'LO': ['W2']}},
    'cluster_bootstrap': {
        'rule': 'when n_offerings_with_class <= 2 for a (cell, class), add an offering-cluster bootstrap CI: resample whole offerings '
                '(offering_id x timeline_source units) with replacement, B = 2000, ci = 0.95; the enrollment bootstrap is still reported',
        'known_cells': {'LO_W1_TEST_c2': '1,000 of 1,000 E from one offering', 'LO_W3_TEST_c1': '1,074 of 1,079 G from one offering'},
        'reason': 'positives from a single offering share one context; enrollment resampling understates the uncertainty'},
    'course_score_ceiling_observed': {
        'definition': 'highest PRIMARY final_score observed in the course over all its enrollments [V3.1.2 §14.1]',
        'role': 'CONTEXT_REPORT_ONLY', 'derived_from_labels': True, 'model_input': 'FORBIDDEN (uses labels of every enrollment, '
        'including evaluation ones)', 'use': 'post-hoc stratification: ceiling bands < 60, 60-85, >= 85; reported per slice and per cell'},
    'checkpoint_selection': {'metric': 'MEAN_PHASE_MACRO_F1', 'split': 'VALIDATION', 'tiebreak': 'MEAN_PHASE_CROSS_ENTROPY_MIN',
                             'log': ['selection_margin', 'selected_epoch', 'n_checkpoints_within_margin'],
                             'note': 'LO W1 TEST class E comes from a single offering (1,000 of 1,000 E; G 525 in '
                                     'TEST, E 252 / G 532 in VALIDATION per SPLIT_REGISTRY block_classes) [V3 §6, '
                                     '§8]; read selection_margin before interpreting LO W1'},
    'prediction_level_context_columns': ['timeline_source', 'duration_days', 'long_offering_flag', 'label_threshold_set',
                                         'n_offerings_with_class', 'course_score_ceiling_observed'],
    'long_offering_flag': {'rule': 'offering duration > 270 days', 'source': '[CL §8], [V3 §8]',
                           'use': 'report-only stratification; not a filter; not a new mandatory subgroup'},
    'sanity_reporting': {'rule': 'S_san+ v1 (primary) and s_cal-based v2 (auxiliary) reported side by side in every cell with all '
                                 'components; the v1 s_ent component sits at the eps floor on 99.8-99.9%-majority slices (LO W2/W3), '
                                 'which is discussed with the v2 column but never used to re-rank pipelines [DEC §2]'},
    'small_subgroup_flag_implementation_note': 'CLOSED 2026-10-06: metrics_core.evaluation.classification_metrics @ 799cf9e applies the '
                                               'registered rule (n < 30 or any class support < 5); regression test '
                                               'tests/test_registry_release_alignment.py::test_small_subgroup_flag_follows_registered_rule; '
                                               'small_support_flag (< 400) lives in model/metrics.py',
}
S_SAN_FORMULA = {
    'v1': {'s_san_formula_version': 's_san_v1_jsd_base2_six_components',
           'components': ['s_nan', 's_maj_jsd', 's_ent', 's_drift', 's_eff', 's_leak'], 'aggregation': 'geometric_mean',
           's_eps_floor': 1e-3, 'jsd_base': 2,
           's_ent': '1 - min(|median(h_i) - 0.5| / 0.5, 1), h_i normalised entropy',
           's_eff': 'run-level: mean of the dynamic mask channels over the REAL TRAIN tensor of the parent imputation input '
                    '(model_inputs/train.parquet, pooled P1-P4); synthetic rows of a balanced artifact are excluded '
                    '(real-row contract, s_eff_definition_version model_input_mask_mean_v1) [DEC §2]',
           's_leak': '1 - 2*max(AUC_probe - 0.5, 0); probe = multinomial logistic regression on the per-phase mask matrix only; '
                     'fit once on the REAL TRAIN rows pooled over P1-P4 (probe_rows_per_phase 0 = all rows) and reused for every '
                     '(eval_split, phase) slice; record n_fit, n_eval, eval_split (real-row contract) [DEC §2]',
           's_drift_reference': 'TRAIN real class distribution before balancing (trpool_class_count)',
           's_maj_jsd_reference': 'true class distribution of the evaluated slice'},
    'v2': {'s_san_formula_version': 's_san_v2_calibration', 'components': ['s_nan', 's_maj_jsd', 's_cal', 's_drift', 's_eff', 's_leak'],
           'aggregation': 'geometric_mean', 's_eps_floor': 1e-3, 's_cal': '1 - ECE_15 (top-label, 15 equal-width bins)'},
}
ACCTEMPO_DEF = {'acctempo_def_version': 'acctempo_m3_v1.1', 'alpha': 0.6, 'beta': 0.4, 'acctempo_eps_floor': 1e-3,
                'formula': 'AccTEMPO_M3 = S_perf^0.6 * S_san+_v1^0.4; S_perf = (macroF1 * BA * (MCC+1)/2 * (kappa+1)/2)^(1/4); '
                           'every factor clipped to [1e-3, 1] before the product',
                'primary_s_san_version': 'v1', 'also_compute': ['v2'],
                'report_rule': 'v1 is the primary comparison of the registry; v2 (s_cal = 1 - ECE_15 in place of '
                               's_ent) is reported only as a calibration sensitivity analysis and never changes the '
                               'primary ranking [DEC §2]',
                'mandatory_columns': ['acctempo_m3', 's_perf', 's_san_plus', 's_nan', 's_maj_jsd', 's_ent', 's_drift', 's_eff', 's_leak',
                                      's_cal', 's_san_plus_v2'],
                'interpretation_rule': 'S_san+ is a data/pipeline quality score, not a predictive score; an AccTEMPO '
                                       'difference is reported together with the S_perf difference and the component '
                                       'that drives it [DEC §2]',
                'bootstrap_rule': 'S_perf, s_nan, s_maj_jsd, s_ent/s_cal, s_drift recomputed per resample; s_eff, s_leak fixed (run-level)',
                'decision_status': 'LOCKED 2026-10-05; primary v1, v2 auxiliary sensitivity [DEC §2]',
                'paper_mapping': 'in the paper AccTEMPO_M3^(cal) = acctempo_m4 is the composite objective, S_perf / '
                                 'macro-F1 / balanced accuracy carry trends and rankings, M3 v1 is the sensitivity '
                                 'and the primary composite of the registry of the meta-dataset (decision 18)'}
EXPERIMENT_SEEDS = {
    'master_seeds': list(MASTER_SEEDS),
    'augmentation_policy': AUGMENTATION_SEED_POLICY,
    'rule': 'materialise one S2 balanced TRAIN artifact per master seed; the S3 model cell with master seed s consumes the S2 '
            'artifact created with the same s; no balanced artifact with a hidden fixed seed is reused across model seeds [DEC §1]',
    's2_plan': {'cells': '2 tasks x 3 windows x 4 imputer parents (V1, V5, V9, V13) x 3 balancers x 3 seeds', 'n_runs': 216,
                'runner': 'modal_jobs/run_augmentation_grid.ps1 -Task CQ|LO -Seeds 42,43,44 (sequential; plan.json + run_summary.csv)',
                'artifact_path': 'meta_release=imputation-v1/L1_runs/task=*/feature_regime=*/window_id=*/phase_id=P4/'
                                 'pipeline_id=V*/model_name=BALANCED_TRAIN_ONLY/seed=<master seed>/run_id=*/attempt_id=*',
                'scope': 'the full P1-P4 TRAIN sequence of the window is balanced once (phase_id=P4); prefixes are never balanced separately'},
    's3_rule': {'runner': 'modal_jobs/run_model_grid.ps1 -AugmentationSeedPolicy match_model_seed (default)',
                'fixed_policy': 'opt-in only: -AugmentationSeedPolicy fixed -AugmentationSeed <s>; mixing the two flags is rejected',
                'parent_resolution': 'model_app._latest_balanced_train requires manifest.seed == augmentation_seed, the registered parent '
                                     'imputation run/attempt, the parent-manifest sha256 and the full release identity',
                'run_id_fields': 'seed, augmentation_seed and parent_augmentation_run_id are part of the hashed run config'},
    'role_seeds': {'seed_model / seed_dataloader': 'int(sha256("{master}|{role}|{task}|{window}|{pipeline_id}|{model_name}")[:8], 16) '
                                                    'mod (2^31 - 1); independent per cell [SEEDS]',
                   'seed_sampler = seed_augmentation': 'the master seed itself (None for pipelines without a balancer)',
                   'seed_preprocess': SEED_PREPROCESS,
                   'superseded_plan_v1_6_rule': f'H(seed, role) = sha256("{{seed}}:{{role}}")[:4 bytes]; H(0, "preprocess") = '
                                                f'{SEED_PREPROCESS_PLAN_V1_6}; never used by a materialised artifact'},
    'manifest_fields': ['seed', 'augmentation_seed', 'augmentation_seed_policy', 'master_seed', 'seed_model', 'seed_sampler',
                        'seed_augmentation', 'seed_dataloader', 'seed_preprocess', 'parent_augmentation_run_id'],
    'status': 'LOCKED 2026-10-05 [DEC §1]',
}
GRID_POLICY = {
    'f1_grid': '17 pipelines x 4 F1 models x 3 windows x 3 seeds per task (612 S3 runs per task); executed in full after the L4 '
               'V0/W1 acceptance pilot; the pilot is an acceptance gate, not a shortlist [DEC §3]',
    'pilot': {'cell': 'one V0/W1 RNN run per task on an L4 [RESP step 4]', 'gpu': 'L4',
              'acceptance': ['no strict-deterministic CUDA error (P2); recommended: a second identical run to show bitwise-equal metrics',
                             f'model_revision == {MODEL_REVISION}',
                             'feature_layout.json lists the four availability-mask bases as dynamic channels',
                             'model input carries every context__* audit field incl. context__label_threshold_set',
                             'one sanity run completes (s_leak probe on real rows)',
                             'inspect_view_grain.py on the Modal Volume: one row per enrollment in every model_inputs split and TEST prefix view']},
    'promotion_rule': 'a cell enters the result tables only after the Volume-level S0/S1 audits and the grain audit '
                      'of its inputs pass',
    'legacy_quarantine': {'what': '51 LO cells materialised before the V3.1 release identity and the v2 feature source',
                          'rule': 'kept on the Volume for provenance, excluded from every export and every table'},
    'scheduled_after_core_s0_s3': ['F0 reference models (CQ_PARTIAL_TRIAD, LO_HEURISTIC_PROGRESS_GRADE)',
                                   'subgroup job incl. TEMPORAL STRICT/OVERLAP slices', 'QA23 on the current-grade group',
                                   'VALIDATION AccTEMPO and per-class export', 'energy fallback when NVML is unavailable'],
    'status': 'LOCKED 2026-10-05 [DEC §3]',
}
REC_RULE = {'rec_rule_version': 'rec_v1.1', 'rec_objective': 'TEST_ACCTEMPO_M3_DELTA', 'rec_eps': 0.005,
            'secondary_objective': 'TEST_MACRO_F1_DELTA', 'utility_lambda_grid': [0, 0.01, 0.02, 0.05],
            'cost_basis': 'ENERGY_IF_MEASURED_ELSE_TIME',
            'cost_basis_rule': 'energy_gpu_run_kwh_ratio when every candidate in the rec_group has a MEASURED value; '
                               'otherwise time_run_total_s_ratio; never mixed inside a rec_group'}

# ---------------------------------------------------------------------------------------------
# Label artifacts (PLAN Table 4; LO replaced by the V3 catalog-normalised contract on 30/09/2026)
# ---------------------------------------------------------------------------------------------
LO_PROXY_CONTRACT = {
    # 19 canonical fields [V3 §4]; every canonical field and every _P1.._P4 variant has is_label_proxy = 1 and is
    # excluded from imputer predictors and from model input in every LO regime. The four problem fields were confirmed
    # by physical name in [V3.1.2 §15.1].
    'contract_id': 'lo_proxy_contract_v3',
    'canonical_fields': {
        'score_weights': ['performance_score', 'video_weight', 'assignment_weight', 'exam_weight', 'course_weight_total'],
        'video': ['watched_videos', 'video_counts', 'watch_percent', 'video_catalog_coverage'],
        'problem': ['assignment_problem_catalog_count', 'exam_problem_catalog_count',
                    'assignment_best_correct_sum', 'exam_best_correct_sum',
                    'assignment_ratio_catalog', 'exam_ratio_catalog',
                    'problem_catalog_coverage', 'problem_score_catalog_coverage'],
        'sensitivity': ['tempo_legacy_unclipped_score', 'tempo_legacy_score_clipped'],
    },
    'n_canonical_fields': 19,
    'names_to_confirm': [],
    'names_confirmed_on': '2026-10-01 [V3.1.2 §15.1]: assignment_problem_catalog_count, exam_problem_catalog_count, '
                          'assignment_best_correct_sum, exam_best_correct_sum (denominators and numerators of the two ratios)',
    'phase_variants_rule': 'any canonical field with suffix _P1, _P2, _P3, _P4 (or the pipeline equivalent) inherits is_label_proxy = 1',
    'exclusion_scope': ['imputer_predictors (QA21)', 'model input of LO_FULL_EARLY, LO_NO_CURRENT_GRADE, LO_NO_PROGRESS'],
    'audit_artifact': 'final_score_contract_audit_v3_1_scored_signal_excluded/{label_semantics_contract, '
                      'proxy_feature_contract, exclusion_reason_summary, score_range_by_profile}',
    'audit_status': 'verified against the V3.1 final-score contract; all 19 fields are label proxies and are '
                    'excluded from imputer/model predictors (status of LO/registries.py)',
    'current_grade_group': {'status': 'LOCKED 2026-10-01 [V3.1 §6]',
                            'columns': ['score_sum', 'score_mean', 'score_std', 'score_fraction_mean', 'score_fraction_std',
                                        'correct_problem_count', 'incorrect_problem_count', 'correct_ratio', 'correct_ratio_std'],
                            'regimes': {'LO_FULL_EARLY': 'included', 'LO_NO_CURRENT_GRADE': 'removed', 'LO_NO_PROGRESS': 'per PLAN §2.6'},
                            'note': 'attempt-level, not catalog-normalised; problem_score_catalog_coverage stays a label proxy in every '
                                    'regime; QA23 (Spearman |rho|, NMI vs final_score) is run per phase on this group and reported'},
}
LABEL_ARTIFACTS = {
    'CQ': {'label_rule_version': RELEASE_SPECS['CQ_V2_2']['label_rule_version'],
           'label_threshold_set': RELEASE_SPECS['CQ_V2_2']['label_threshold_set'],
           'aliases': {'label_rule_version': ['CQ_TRIAD_PROXIMITY_v1 (PLAN v1.6 name)'], 'label_threshold_set': ['PRIMARY (PLAN v1.6 name)']},
           'zero_activity_policy': {'rule': '200,000 enrollments with cq_active_event_any = 0 and CQ_label_final = warning are removed '
                                            'from the labelled population by a deterministic hash sample (sha256 of "20260917:" + '
                                            'enrollment_id, lowest 200,000 ranks); their label is set to NULL with cq_exclusion_reason = '
                                            'v3_sampled_zero_activity_warning_removal; every other zero-activity enrollment keeps its label',
                                    'source': 'CQ/Feature_extraction/labels/build_cq_labels.py @ dff9a3f (LABEL_VERSION, zero_activity_warning)'},
           'score': 'cq_score_g_final = 1 - TRIAD_distance_final/sqrt(3) (alias CQ_proximity_final)',
           'thresholds': {'W': '< 0.10', 'A': '[0.10, 0.30)', 'G': '>= 0.30'},
           'invalid_component_policy': 'NULL with exclusion_reason; never coerced to W',
           'population': {'n_enrollments': 2684090, 'source': 'release V1 (REPORT_CQ_V1); [CL §8.3] distinct enrollment 2,684,090',
                          'class_counts': {'c0': 2582414, 'c1': 56129, 'c2': 45547}}},
    'LO': {
        'label_rule_version': RELEASE_SPECS['LO_V3_1']['label_rule_version'],
        'label_threshold_set': RELEASE_SPECS['LO_V3_1']['label_threshold_set'],
        'aliases': {'label_threshold_set': ['CATALOG_NORMALIZED_PRIMARY_V3 (registry name until 2026-10-04)']},
        'v3_1_change': 'same formula and bands as V3; courses without any observed attempt in every weighted assignment/exam '
                       'component are excluded with reason no_scored_signal_in_course (102 courses, 172,003 enrollments) [V3.1 §4]',
        'label_field': 'LO_performance_label_3', 'score_field': 'performance_score',
        'score_semantics': 'activity_derived_weighted_score',
        'final_grade_claim': 'not_an_independently_observed_final_grade',
        'formula': 'performance_score = video_weight*watch_percent + assignment_weight*assignment_ratio_catalog '
                   '+ exam_weight*exam_ratio_catalog',
        'components': {
            'watch_percent': 'min(1, watched_videos / video_counts)',
            'assignment_ratio_catalog': 'sum over catalog assignment problems of best automatic correct ratio '
                                        '(best score / full score over attempts) / catalog assignment problem count; unattempted = 0',
            'exam_ratio_catalog': 'same rule over catalog exam problems; unattempted = 0',
            'exam_problem_rule': 'exam problems = problems of the last hierarchical chapter when the course has exam_weight; '
                                 'every other problem is an assignment problem [LO §5]',
            'weights': 'course_limit.csv (video, assignment, exam); weight total must equal 100',
        },
        'structural_bound': [0.0, 100.0],
        'thresholds': {'ID': '[0, 60)', 'G': '[60, 85)', 'E': '[85, 100]'},
        'monotone_in_performance': True,
        'sensitivity_sets': {
            'TEMPO_LEGACY_CLIP': {'rule': 'legacy attempt-level score (exam component = sum of correct ratios over attempted exam '
                                          'problems, not normalised) clipped at 100; same bands', 'role': 'SENSITIVITY_ONLY',
                                  'note': 'reproduces the CD2/TEMPO prevalence regime'},
        },
        'superseded_versions': [
            {'label_rule_version': 'lo_operational_performance_v1', 'reason': 'exam component unbounded (sum of correct ratios), '
             'score > 100 kept as E; 21,141 enrollments > 100 [LO §8]'},
            {'label_rule_version': 'lo_final_score_sourcefaithful_v2', 'reason': 'score > 100 mapped to I/D: non-monotone in '
             'performance (Danh_gia_LO_V2.2_nhan.docx §2); replaced by V3 [V3 §2]'},
            {'label_rule_version': 'lo_final_score_catalog_normalized_v3', 'reason': 'kept courses with no scored signal at all '
             '(profile EXAM max 0.000); replaced by V3.1 after the course-ceiling audit [V3.1 §4, §5]'},
        ],
        'cohort': {
            'raw_enrollments': 11807090, 'eligible_enrollments': 2605423, 'eligible_share_of_raw': 0.22067, 'eligible_courses': 711,
            'class_counts': {'c0': 2596424, 'c1': 6996, 'c2': 2003},
            'exclusion_reasons': {'missing_course_limit_weights': {'enrollments': 8615401, 'courses': 3610},
                                  'missing_assignment_problem_catalog': {'enrollments': 200140, 'courses': 159},
                                  'no_scored_signal_in_course': {'enrollments': 172003, 'courses': 102,
                                                                 'rule': 'no observed attempt in every weighted assignment/exam component'},
                                  'nonpositive_course_weight_total': {'enrollments': 134618, 'courses': 102},
                                  'course_weight_total_not_100': {'enrollments': 69729, 'courses': 16},
                                  'missing_exam_problem_catalog': {'enrollments': 9776, 'courses': 1}},
            'source': '[V3.1 §4]',
            'technical_exclusions_inside_assigned_slices': {
                # label rows that carry a rolling block but are not label-eligible; outside the split population [V3.1 §9]
                'by_slice_and_reason': {'A': {'missing_assignment_problem_catalog': 37, 'course_weight_total_not_100': 154,
                                              'missing_exam_problem_catalog': 943, 'nonpositive_course_weight_total': 1},
                                        'T1': {'missing_assignment_problem_catalog': 1},
                                        'T2': {'missing_assignment_problem_catalog': 2453, 'course_weight_total_not_100': 361,
                                               'missing_exam_problem_catalog': 55, 'nonpositive_course_weight_total': 6},
                                        'T3': {'missing_assignment_problem_catalog': 8946, 'course_weight_total_not_100': 4980,
                                               'missing_exam_problem_catalog': 61, 'nonpositive_course_weight_total': 10}},
                'total': 18008},
        },
        'label_status': 'FINAL 2026-10-01 [V3.1.2 §14.4]: no V3.2; label, split and materialize are not rebuilt for the ceiling finding',
        'course_score_ceiling': {
            # course_score_ceiling_observed = highest PRIMARY score observed in the course [V3.1 §5], [V3.1.2 §14.1]
            'ceiling_below_60': {'courses': 493, 'enrollments': 1668604, 'share_of_cohort': 0.64044},
            'ceiling_below_85': {'courses': 675, 'enrollments': 2372394, 'share_of_cohort': 0.91056},
            'ceiling_ge_60': {'courses': 218, 'enrollments': 936819, 'share_of_cohort': 0.35956},
            'ceiling_ge_85': {'courses': 36, 'enrollments': 233029, 'share_of_cohort': 0.08944},
            'remaining_no_scored_signal_candidates': 0,
            'decision': 'no automatic drop of low-ceiling courses; ceiling is a report-only context field [V3.1 §5], [V3.1.2 §14.1]',
            'implication': 'class G can only occur in 218 courses, class E in 36 courses',
            'by_slice': {  # [V3.1.2 §14.3]; sums to the cohort, no UNASSIGNED
                'A': {'enrollments': 1787557, 'ceiling_ge_60': 659474, 'ceiling_ge_85': 166159},
                'T1': {'enrollments': 156681, 'ceiling_ge_60': 59054, 'ceiling_ge_85': 10237},
                'T2': {'enrollments': 401686, 'ceiling_ge_60': 120925, 'ceiling_ge_85': 24864},
                'T3': {'enrollments': 259499, 'ceiling_ge_60': 97366, 'ceiling_ge_85': 31769}},
            'prevalence_within_reachable_courses': {  # derived from [V3.1.2 §4.1, §8, §14.3]: class count / reachable enrollments
                'G_given_ceiling_ge_60': {'A': 0.00716, 'T1': 0.01790, 'T2': 0.00038, 'T3': 0.01205},
                'E_given_ceiling_ge_85': {'A': 0.00394, 'T1': 0.12230, 'T2': 0.00072, 'T3': 0.00246},
                'reading': 'reachable-course shares are similar across slices (30-38% for >= 60), yet G within reachable courses is 47x '
                           'lower in T2 than in T1: the T1 vs T2/T3 contrast is within-course temporal variation, not course composition; '
                           'log coverage per slice (S0) remains the last alternative explanation to check'},
        },
        'catalog_denominator_audit': {  # [V3.1.2 §14.2]; artifact catalog_denominator_audit_v3_1_r2
            'active_problem_rule': 'catalog problem with >= 1 automatic-score event from any enrollment of the course; only components '
                                   'with positive weight enter the denominator',
            'active_ratio_by_ceiling_band': {'<60': {'courses': 493, 'enrollments': 1668604, 'p50': 0.900, 'p90': 1.000, 'mean': 0.740},
                                             '60-<85': {'courses': 182, 'enrollments': 703790, 'p50': 1.000, 'p90': 1.000, 'mean': 0.986},
                                             '>=85': {'courses': 36, 'enrollments': 233029, 'p50': 1.000, 'p90': 1.000, 'mean': 0.993}},
            'conclusion': 'inflated catalogs do not explain the low ceilings for the bulk of courses (median active ratio 0.90 in the '
                          '< 60 band); the mean of 0.74 shows a tail of courses with inactive catalog items, to be described, not corrected',
            'decision': 'keep catalog-normalised V3.1 as PRIMARY; active-catalog denominator not adopted; no V3.2',
        },
        'score_range_by_profile': {
            # [V3.1 §7] after the no_scored_signal exclusion; profile EXAM no longer exists
            'VIDEO': {'eligible': 7377, 'min': 0.0, 'max': 25.806, 'E': 0, 'G': 0},
            'ASSIGNMENT+EXAM': {'eligible': 76661, 'min': 0.0, 'max': 100.0, 'E': 220, 'G': 150},
            'ASSIGNMENT': {'eligible': 15069, 'min': 0.0, 'max': 100.0, 'E': 28, 'G': 25},
            'VIDEO+ASSIGNMENT': {'eligible': 887408, 'min': 0.0, 'max': 90.0, 'E': 4, 'G': 623},
            'VIDEO+ASSIGNMENT+EXAM': {'eligible': 1618809, 'min': 0.0, 'max': 97.198, 'E': 1751, 'G': 6198},
            'VIDEO+EXAM': {'eligible': 99, 'min': 0.0, 'max': 5.0, 'E': 0, 'G': 0},
            'removed_by_no_scored_signal': {'EXAM': 31334, 'VIDEO+ASSIGNMENT+EXAM': 117389, 'VIDEO+ASSIGNMENT': 22097,
                                            'VIDEO+EXAM': 922, 'ASSIGNMENT': 200, 'ASSIGNMENT+EXAM': 61, 'total': 172003},
        },
        'proxy_contract': LO_PROXY_CONTRACT,
        'invalid_component_policy': 'enrollment not label-eligible -> excluded with proxy_exclusion_reason; never coerced to ID',
    },
}

# ---------------------------------------------------------------------------------------------
# Split registry: shared CQ calendar, per-task split_version (locked 29-30/09/2026)
# ---------------------------------------------------------------------------------------------
SPLIT_REGISTRY = {
    'scheme_version': 'v2_family_shared_calendar',
    'scenario': 'hybrid',
    'scheme': 'A = offerings ending on or before a_boundary (CQ anchor: earliest 60% CQ enrollments by offering_end_date); '
              'future pool cut at explicit calendar boundaries into T1, T2, T3; inside each slice whole units are paired '
              'into VALIDATION/TEST blocks (T1->B,C; T2->D,E; T3->F,G) with tempo_fix.split_v2._greedy_pair_split',
    'unit': 'offering_id x timeline_source; a unit is never split across blocks; an enrollment belongs to exactly one block',
    'windows': {'W1': ['A', 'B', 'C'], 'W2': ['A+B+C', 'D', 'E'], 'W3': ['A+B+C+D+E', 'F', 'G']},
    'calendar': {
        'anchor_task': 'CQ',
        'a_boundary': '2020-07-31', 'slice_boundaries': {'T1': '2020-09-13', 'T2': '2020-12-31', 'T3': '2022-01-18'},
        'tau_w': {'W1': '2020-07-31', 'W2': '2020-09-13', 'W3': '2020-12-31'},
        'slice_calendar_days': {'T1': 44, 'T2': 109, 'T3': 383},
        'source': '[CL §2 boundaries], [V3 §5 tau_w]; both tasks use the same four dates',
    },
    'temporal_rule': 'LABEL_TIME_ORDERING: tau_w = latest TRAIN offering_end_date <= earliest VALIDATION/TEST offering_end_date '
                     'in every window',
    'qa22': {'hard': ['end_order_ok', 'eval_size_ok'], 'min_eval_enrollments': 1,
             'reported_only': ['ev_train_overlap_share', 'p1_cutoff_overlap_share', 'days_train_end_to_test_start',
                               'temporal_strict_share_P1_P4'],
             'revised_on': '2026-09-28', 'locked_on': '2026-09-30',
             'reason': 'SPLIT_V2_QA_INCIDENT_REPORT: concurrent offerings make any start-date purge remove 90-100% of the '
                       'evaluation sets; overlap is inherent to MOOC data and is analysed as a slice'},
    'overlap_metrics': {
        'ev_train_overlap_share': 'share of evaluation enrollments whose offering_start_date < tau_w (offering-start based) [CL §3]',
        'p1_cutoff_overlap_share': '1 - temporal_strict_share(P1, split): share whose P1 cutoff < tau_w [CL §3]',
        'rule': 'both columns are kept; neither replaces the other',
    },
    'purge_mode': 'NONE',
    'sensitivity_exclusions': ['TEST_SIDE_PURGE', 'TRAIN_EMBARGO'],
    'embargo_gap_days': 0,
    'temporal_slice': {'subgroup_axis': 'TEMPORAL', 'values': ['STRICT', 'OVERLAP'],
                       'rule': 'STRICT when cutoff_k(e) = enroll_time + q_k*(offering_end_date - enroll_time) >= tau_w; computed per '
                               '(enrollment, phase) from stored predictions; reported for every run and every phase P1-P4; '
                               'not part of the five mandatory meta-model subgroups; empty slice -> NULL with SLICE_EMPTY'},
    'long_offering': {'decision': 'KEEP_UNITS', 'decided_on': '2026-09-30', 'source': '[V3 §8]',
                      'threshold_days': 270,
                      'context_columns': ['timeline_source', 'duration_days', 'long_offering_flag'],
                      'no_new_mandatory_subgroup': True,
                      'evidence': {'course_specific_timeline': {'p50': 121, 'p90': 345, 'max': 506, 'enrollment_share_gt_270d': 0.01457},
                                   'global_template_fallback': {'p50': 127, 'p90': 426, 'max': 481, 'enrollment_share_gt_270d': 0.55124},
                                   'enrollment_anchored_proxy': {'p50': 152, 'p90': 212, 'max': 212, 'enrollment_share_gt_270d': 0.0}}},
    'tasks': {
        'CQ': {'split_version': RELEASE_SPECS['CQ_V2_2']['split_version'], 'split_version_alias': 'v2.2 (report name)',
               'release_id': 'CQ_V2_2', 'phase_version': RELEASE_SPECS['CQ_V2_2']['phase_version'],
               'registry_id': RELEASE_SPECS['CQ_V2_2']['split_registry_id'], 'pairing': 'balanced',
               'population': 2684090, 'label_rule_version': RELEASE_SPECS['CQ_V2_2']['label_rule_version'],
               'label_threshold_set': RELEASE_SPECS['CQ_V2_2']['label_threshold_set'],
               'blocks': {'A': 1609276, 'B': 175689, 'C': 178095, 'D': 180485, 'E': 180482, 'F': 180032, 'G': 180031},
               'qa22': {'W1': 'PASS', 'W2': 'PASS', 'W3': 'PASS'},
               'assignment_qa': {'multi_block_enrollments': 0, 'multi_split_per_window': 0, 'multi_block_units': 0, 'unmapped': 0},
               'status': 'LOCKED', 'source': '[CL §2, §7.5, §8.3]'},
        'LO': {'split_version': RELEASE_SPECS['LO_V3_1']['split_version'],
               'split_version_alias': 'v3_1_scored_signal_excluded (report name; the view directories keep this suffix)',
               'release_id': 'LO_V3_1', 'phase_version': RELEASE_SPECS['LO_V3_1']['phase_version'],
               'registry_id': RELEASE_SPECS['LO_V3_1']['split_registry_id'],
               'pairing': 'rarest_first', 'population': 2605423, 'label_rule_version': RELEASE_SPECS['LO_V3_1']['label_rule_version'],
               'label_threshold_set': RELEASE_SPECS['LO_V3_1']['label_threshold_set'],
               'blocks': {'A': 1787557, 'B': 78090, 'C': 78591, 'D': 200842, 'E': 200844, 'F': 129426, 'G': 130073},
               'block_classes': {'A': {'c0': 1782182, 'c1': 4720, 'c2': 655}, 'B': {'c0': 77306, 'c1': 532, 'c2': 252},
                                 'C': {'c0': 77066, 'c1': 525, 'c2': 1000}, 'D': {'c0': 200812, 'c1': 23, 'c2': 7},
                                 'E': {'c0': 200810, 'c1': 23, 'c2': 11}, 'F': {'c0': 129283, 'c1': 94, 'c2': 49},
                                 'G': {'c0': 128965, 'c1': 1079, 'c2': 29}},
               'qa22': {'W1': 'PASS', 'W2': 'PASS', 'W3': 'PASS'},
               'assignment_qa': {'multi_block_enrollments': 0, 'multi_split_per_window': 0, 'multi_block_units': 0, 'unmapped': 0,
                                 'note': 'source audits available; refresh against the V3.1 release after materialize [V3.1 §13]'},
               'superseded': ['v2_2_reference (label lo_operational_performance_v1)',
                              'v2.2.sourcefaithful (label lo_final_score_sourcefaithful_v2)',
                              'v3_catalog_normalized (label lo_final_score_catalog_normalized_v3)'],
               'relation_to_cq': 'same calendar, same unit rule, different population and label; distinct split_version by design',
               'single_offering_cells': {'W1_TEST_c2': '1,000 of 1,000 E from the top-E offering of T1 (79.87% of 1,252)',
                                         'W3_TEST_c1': '1,074 of 1,079 G from the top-G offering of T3'},
               # derived from block_classes above (shares in percent of the block); read before any LO W1 VALIDATION-vs-TEST comparison
               'derived_minority_shares_pct': {'A': {'c1_G': 0.264, 'c2_E': 0.037}, 'B': {'c1_G': 0.681, 'c2_E': 0.323},
                                               'C': {'c1_G': 0.668, 'c2_E': 1.272}, 'D': {'c1_G': 0.011, 'c2_E': 0.003},
                                               'E': {'c1_G': 0.011, 'c2_E': 0.005}, 'F': {'c1_G': 0.073, 'c2_E': 0.038},
                                               'G': {'c1_G': 0.830, 'c2_E': 0.022},
                                               'note': 'W1: the E prior in TEST (C) is 3.9x VALIDATION (B) and 34x '
                                                       'TRAIN (A), and all TEST E rows belong to one offering; a '
                                                       'majority predictor scores macro-F1 0.330 and balanced '
                                                       'accuracy 0.333 on C (check 15)'},
               'status': 'LOCKED 2026-10-01 [V3.1 §12]; catalog-denominator audit closed without a V3.2, so no further re-pair is '
                         'foreseen [V3.1.2 §14.4]',
               'source': '[V3.1 §6.1, §8]'},
    },
    'evaluation_windows': {'CQ': {'primary': ['W1', 'W2', 'W3']},
                           'LO': {'primary': ['W1'], 'exploratory': ['W2', 'W3'],
                                  'reason': 'LO W2 minority support 7-23 per split, LO W3 E 29-49 and TEST G 99.5% from one '
                                            'offering [V3 §6, §8]; all windows are still run so the meta-dataset is complete',
                                  'status': 'CONFIRMED 2026-10-01 [V3.1 §6]'}},
    'run_manifest_required': ['scenario', 'release_id', 'split_version', 'phase_version', 'split_registry_id', 'parent_manifest_id',
                              'parent_audit_ids', 'code_hash', 'config_hash', 'seed', 'augmentation_seed', 'augmentation_seed_policy',
                              'parent_imputation_run_id', 'parent_augmentation_run_id', 'label_rule_version', 'label_threshold_set',
                              'feature_source', 'model_revision'],
    'release_manifest_required': ['task', 'release_id', 'split_registry_id', 'split_version', 'phase_version',
                                  'feature_dictionary_version', 'label_rule_version', 'label_threshold_set'],
}


def validate_release_alignment() -> None:
    """Fail loudly if the label/split registries drift from the release identities."""
    for rid, spec in RELEASE_SPECS.items():
        task = spec['task']
        lab, spl = LABEL_ARTIFACTS[task], SPLIT_REGISTRY['tasks'][task]
        assert lab['label_rule_version'] == spec['label_rule_version'], (rid, lab['label_rule_version'])
        assert lab['label_threshold_set'] == spec['label_threshold_set'], (rid, lab['label_threshold_set'])
        for key in ('split_version', 'phase_version', 'label_rule_version', 'label_threshold_set'):
            assert spl[key] == spec[key], (rid, key, spl[key], spec[key])
        assert spl['registry_id'] == spec['split_registry_id'] and spl['release_id'] == rid, rid


def all_registries() -> Dict[str, object]:
    pipes = build_pipeline_registry()
    validate_pipeline_registry(pipes)
    validate_release_alignment()
    return {'release_specs': RELEASE_SPECS, 'feature_source': FEATURE_SOURCE,
            'pipeline_registry': pipes, 'model_registry': MODEL_REGISTRY, 'metric_def': METRIC_DEF,
            's_san_formula': S_SAN_FORMULA, 'acctempo_def': ACCTEMPO_DEF, 'experiment_seeds': EXPERIMENT_SEEDS,
            'grid_policy': GRID_POLICY, 'rec_rule': REC_RULE,
            'label_artifacts': LABEL_ARTIFACTS, 'split_registry': SPLIT_REGISTRY, 'sampling_strategy': SAMPLING_STRATEGY}


def write_registries(outdir: str) -> Dict[str, str]:
    """Write every registry as YAML (if PyYAML available) and JSON, plus registry_manifest.json with sha256."""
    os.makedirs(outdir, exist_ok=True)
    regs = all_registries()
    manifest = {'registry_revision': REGISTRY_REVISION}
    try:
        import yaml  # type: ignore
    except Exception:  # pragma: no cover
        yaml = None
    for name, obj in regs.items():
        with open(os.path.join(outdir, f'{name}.json'), 'w', encoding='utf-8', newline='\n') as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        if yaml is not None:
            with open(os.path.join(outdir, f'{name}.yaml'), 'w', encoding='utf-8', newline='\n') as f:
                yaml.safe_dump(obj, f, allow_unicode=True, sort_keys=False)
        manifest[name] = sha256_of(obj)
    with open(os.path.join(outdir, 'registry_manifest.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(manifest, f, indent=2)
    return manifest


if __name__ == '__main__':  # pragma: no cover
    import sys
    print(json.dumps(write_registries(sys.argv[1] if len(sys.argv) > 1 else 'registries_out'), indent=2))
