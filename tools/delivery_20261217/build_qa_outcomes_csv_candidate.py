# -*- coding: utf-8 -*-
"""Assemble qa_outcomes_release_r3.csv from qa_results_raw.json (output of run_qa_release_r3.py) + NOT_RUN entries."""
import csv, hashlib, json, os
OUT = os.environ['B2_OUT']
raw = json.load(open(OUT + '/qa_results_raw.json', encoding='utf-8'))
R = raw['results']
TREE = ' Check code: tempo_fix of the 2026-11-26 handover (file tree hash in handoff_2026-11-26_tree_sha256.txt; qa_checks.py sha256 2ef9fc51...09f3f), copied verbatim into run_qa_release_r3.py.'
NAMES = {
 'QA01': ('Full grid', 'assembly release L3'), 'QA02': ('Before pairing', 'assembly release L3'), 'QA03': ('Delta identity', 'assembly release L3'),
 'QA04': ('Delta decomposition', 'assembly release L3'), 'QA05': ('Metric recomputation', 'facts L2'), 'QA06': ('Confusion matrix totals', 'facts L2'),
 'QA07': ('Probabilities', 'facts L2'), 'QA08': ('Cell accounting', 'profile S0'), 'QA09': ('Unavailable monotone', 'profile S0'),
 'QA10': ('Fixed labels', 'profile S0'), 'QA11': ('No future imputation', 'facts L2'), 'QA12': ('Synthetic samples only in TRAIN', 'facts L2'),
 'QA13': ('One checkpoint, one preprocessing', 'facts L2'), 'QA14': ('Sanity tests', 'facts L2'), 'QA15': ('Seen flag', 'facts L2'),
 'QA16': ('File integrity', 'release file'), 'QA17': ('Units', 'release file'), 'QA18': ('NULL with reason', 'assembly release L3'),
 'QA19': ('Column roles', 'release file'), 'QA20': ('Unique keys', 'assembly release L3'), 'QA21': ('Preprocessing leak guard', 'profile S0'),
 'QA22': ('Split label time order', 'profile S0'), 'QA23': ('Label proxy relation audit (CQ: 8 approved behavioural prefixes exempted by decision 21)', 'profile S0'),
 'QA24': ('Run-level invariants (s_eff constant within a run)', 'assembly release L3')}
NOTRUN = {
 'QA11': ('cells (n_cells_imputed_in_unavailable)', 'Not run: the column n_cells_imputed_in_unavailable (and every count of imputed cells) is not in the release table (it exists only in the schema imputation_core/meta_storage.py), and no matching run-level figures were found for the 36 units of this release. Not inferred from an older release. The counts need to be exported from the imputation worker.'),
 'QA12': ('run / predictions VALIDATION-TEST', 'Not run: needs sample-level predictions with the synthetic-sample flag, or trpool_n_synth per run; the release table has no such column. The S2 sampling packages found (CQ/resuilt/cq_s2_sampling_seed42_partial_20261103, LO/resuilt/lo_s2_sampling_seed42_20261106) cover only seed 42, have status PARTIAL, and measure the sampling target rather than the QA12 check, so they are not cited as evidence. Not inferred from an older release.'),
 'QA13': ('run (P1-P4)', 'Not run: the release table has no per-phase checkpoint_sha256/preprocessor_sha256 (only reference_checkpoint_sha256 and reference_layout_sha256 of the Mantis branch); the facts packages have only the run-level feature_layout_sha256. The checkpoint hash per phase needs to be taken from run_manifest.'),
 'QA14': ('test', 'Not run: no result of the 6 sanity tests of Scenario §3.5 tied to this release was found (sanity_components.csv of the facts packages holds the components of the S_san+ score, not the results of the 6 tests). tempo_fix/sanity.py can be run if checkpoints are available; not done.'),
 'QA17': ('columns', 'Not run: the column dictionary has no unit field; the suffixes of column names (_s, _kwh, _mb...) are not enough to assert the unit (s, MB, W, kWh, gCO2e, USD). An official unit table is needed for the comparison.'),
 'QA21': ('rows / conditions', 'Not run: the release table has no qa_leak_guard_ok flag (the 7 qa_* flags present are metric_recompute, pairing, delta_identity, decomposition, run_level_invariant, leak_probe_identity, v0_zero_delta, all true on 73,440 rows, see evidence/ROWFLAGS_check.csv, and they cannot replace QA21). The conditions (duplicate keys between partitions, TRAIN labels after train_cutoff - embargo, preprocessor fitted on TRAIN, imputer_predictors not containing is_label_proxy = 1) need run/split-level artefacts, which do not exist for this release.'),
 'QA22': ('split (task x window)', 'Not run for this release. There is input-data-level evidence but it is not tied by hash to the release manifest: CQ/resuilt/m07_split_evidence_received_20261107/qa22.csv (CQ V2.2, qa22_ok = True for W1-W3, sha256 4baf3d5dd4e0f98a...); for LO there is only a split evidence package marked "partial" (LO/resuilt/lo_split_evidence_20261106) with no explicit qa22 result. PASS is not recorded, following the rule of not inferring from an earlier version. tempo_fix/split_v2.qa22 can be run cheaply on the split registries CQ V2.2 and LO V3.1 if the reviewer accepts them as inputs of the release.'),
 'QA23': ('phase x task', 'Not run for this release. Input-level evidence exists only for CQ: CQ/resuilt/cq_qa23_detail_20261103 (qa23_ok = true P1-P4, unreviewed_proxy_count = 0, proxy_in_imputer_predictors = 0, from qa23_v2_2.zip) and it is not tied by hash to the release manifest; no equivalent result was found for LO. PASS is not recorded. tempo_fix/feature_dictionary.qa23 can be run cheaply if the feature dictionary + imputer_predictors of the two tasks are available.'),
}

R3SAME = 'Release r3: status as in release r2 (this check scope is not part of B-1..B-4; the r3 inputs do not change the condition already recorded).'
EXTRA = {
 'QA14': 'Release r3 (B-5): kept NOT_RUN following the author decision of 06/12/2026 (the QA table does not change when the release is closed). The evidence produced later has been received: the six-test run of 05/12/2026 (package qa14_six_tests_full_run_20261206): 42 rows, 0 violations, 100% of samples; its scope is the shared feature table of the hybrid scenario and the two views, not attributable to each unit; for limits 1-6 see the README of that package. PASS is not recorded for each unit.',
}
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()
rows = []
for q in [f'QA{i:02d}' for i in range(1, 25)]:
    nm, layer = NAMES[q]
    if q in R:
        r = R[q]
        ev = r['evidence_file']; evs = sha(OUT + '/' + ev) if ev else ''
        note = r['note'] + (TREE if r['kind'] == 'recomputed' else (' Check code: tempo_fix 2026-11-26 used only for the computation on the tables.' if q == 'QA07' else ''))
        rows.append([q, nm, layer, r['unit'], r['n_units_checked'], r['n_pass'], r['n_fail'], r['status'], ev, evs, raw['run_date'], raw['code_commit'], note])
    else:
        u, n = NOTRUN[q]
        rows.append([q, nm, layer, u, 0, 0, 0, 'NOT_RUN', '', '', raw['run_date'], raw['code_commit'], (EXTRA.get(q, R3SAME) + ' ' + n)])
with open(OUT + '/qa_outcomes_release_r3.csv', 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.writer(f)
    w.writerow(['check_id', 'name', 'layer', 'unit', 'n_units_checked', 'n_pass', 'n_fail', 'status', 'evidence_file', 'evidence_sha256', 'run_date', 'code_commit', 'note'])
    w.writerows(rows)
for r in rows:
    print(r[0], r[7], r[4], r[5], r[6], r[8])
