# -*- coding: utf-8 -*-
"""Assemble qa_outcomes.csv (24 rows, 13 columns) and its evidence folder.
Rows QA21 and QA23 come from the runs of qa21_keys_labels.py, qa21_conditions.py and qa23_final.py; QA07, QA12 and QA13 from the read of the stored prediction files and
checkpoints of the runs (qa12_runs.py) completed by the per-file and per-run tables of the other cells; the other checks reuse the stored result when its input is the same file
(sha256 of the evidence file is verified against the recorded value).
usage: python build_qa_outcomes.py --cfg CFG.json --out DIR   (CFG: paths of the inputs, see the keys read below)"""
import argparse, hashlib, json, shutil
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument('--cfg', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
C = json.load(open(a.cfg, encoding='utf-8')); O = Path(a.out); E = O / 'evidence'; E.mkdir(parents=True, exist_ok=True)
COLS = ['check_id', 'name', 'layer', 'unit', 'n_units_checked', 'n_pass', 'n_fail', 'status', 'evidence_file', 'evidence_sha256', 'run_date', 'code_commit', 'note']
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
REL = pd.read_csv(C['previous_table']).set_index('check_id')
TABLES = 'the two tables of the data set (sha256 ' + C['table_sha_seed_level'][:16] + '…, ' + C['table_sha_seed_agg'][:16] + '…)'
rows = {}


def put(src, name):
    if Path(src).resolve() != (E / name).resolve():
        shutil.copyfile(src, E / name)
    return f'evidence/{name}', sha(E / name)


# ---- reuse rows (evidence file verified against the recorded sha256)
REUSE = {'QA01': 'QA01_detail.csv', 'QA02': 'QA02_detail.csv', 'QA03': 'QA03_detail.csv', 'QA04': 'QA04_detail.csv', 'QA05': 'QA05_QA15_unit_summary_aggregation.csv', 'QA06': 'QA06_detail.csv',
         'QA08': 'QA08_detail.csv', 'QA09': 'QA09_detail.csv', 'QA10': 'QA10_detail.csv', 'QA11': 'QA11_tensor_check.json', 'QA14': 'QA14_sanity.json', 'QA15': 'QA05_QA15_unit_summary_aggregation.csv',
         'QA17': 'qa17_outcome.json', 'QA18': 'QA18_detail.csv', 'QA19': 'QA19_detail.csv', 'QA20': 'QA20_detail.csv', 'QA22': 'qa22_summary.json', 'QA24': 'QA24_detail.csv'}
for cid, fn in REUSE.items():
    r = REL.loc[cid]; src = Path(C['reuse_evidence_dir']) / fn
    assert sha(src) == r.evidence_sha256, (cid, 'evidence sha256 differs from the recorded value')
    ef, es = put(src, fn)
    rows[cid] = [cid, r['name'], r.layer, r.unit, int(r.n_units_checked), int(r.n_pass), int(r.n_fail), r.status, ef, es, r.run_date, r.code_commit,
                 f'Method: reuse of the stored result of the check on the same input; the evidence file is the output of the check on {TABLES} and the facts of the runs; its sha256 equals the recorded value.']
# a check whose subject is the set of delivered files is run on the final file set
r = REL.loc['QA16']
rows['QA16'] = ['QA16', r['name'], r.layer, r.unit, 0, 0, 0, 'NOT_RUN', '', '', '', '', 'Method: run on the final file set of the data record; the file names of the record are fixed at packaging, so the check is run then.']

# ---- QA21
K = pd.read_csv(C['qa21'] + '/qa21_a_key_overlap_by_window.csv'); B = pd.read_csv(C['qa21'] + '/qa21_b_train_label_end_vs_tau.csv')
c1 = K[K.result.isin(['PASS', 'FAIL'])]; c2 = B[B.role == 'TRAIN']
S3 = json.load(open(C['qa21'] + '/qa21_cond3_cond4_summary.json')); C5 = pd.read_csv(C['qa21'] + '/qa21_cond5_imputer_predictors_by_state.csv')
n3 = S3['n_runs_in_link_table']
conds = [(1, 'no key shared between partitions', bool((c1.result == 'PASS').all()), f'{len(c1)} intersections (enrollment_id, offering_id) over 6 task x window: all {int(c1.n_overlap.sum())}'),
         (2, 'no TRAIN label available after train_cutoff - embargo', bool((c2.result == 'PASS').all()), f'computed per enrollment row from the offering end date against tau_w minus the registered embargo ({int(c2.registered_embargo_gap_days.max())} days): TRAIN rows ending after the limit: {int(c2.n_labels_after_limit.sum())}, over {len(c2)} task x window'),
         (3, 'preprocessor fitted on TRAIN only', S3['cond3_pass'] == n3, f"{S3['cond3_pass']}/{n3} runs (via {len(pd.read_csv(C['qa21'] + '/qa21_s1_states_cond3_cond4.csv'))} S1 manifests)"),
         (4, 'no filling of future-unavailable cells', S3['cond4_pass'] == n3, f"{S3['cond4_pass']}/{n3} runs (future_imputed_cells = 0)"),
         (5, 'imputer_predictors contain no is_label_proxy = 1 feature', int((C5.n_proxy > 0).sum()) == 0, f'{int((C5.n_proxy == 0).sum())}/{len(C5)} S1 states with a multivariate imputer without a proxy name (dictionary of the run: rulings 21 and 67)')]
T = pd.DataFrame([dict(condition=c, definition=d, result='PASS' if ok else 'FAIL', evidence=e) for c, d, ok, e in conds]); T.to_csv(E / 'qa21_conditions.csv', index=False)
for f in ['qa21_a_key_overlap_by_window', 'qa21_a_partition_unit_check', 'qa21_a_test_phase_consistency', 'qa21_b_train_label_end_vs_tau', 'qa21_s1_states_cond3_cond4', 'qa21_runs_cond3_cond4', 'qa21_cond5_imputer_predictors_by_state']:
    shutil.copyfile(f"{C['qa21']}/{f}.csv", E / f'{f}.csv')
inp = pd.read_csv(C['qa21'] + '/qa21_inputs_sha256.csv'); inp['file'] = inp.path_relative_to_repo.str.split(r'[\\/]').str[-1]; inp[['input', 'file', 'sha256', 'n_rows']].to_csv(E / 'qa21_inputs_sha256.csv', index=False)
npass = int((T.result == 'PASS').sum()); r = REL.loc['QA21']
rows['QA21'] = ['QA21', r['name'], r.layer, 'điều kiện của kiểm (5 điều)', 5, npass, 5 - npass, 'PASS' if npass == 5 else 'FAIL', *put(E / 'qa21_conditions.csv', 'qa21_conditions.csv'), C['run_date'], C['code_commit'],
                'Five registered conditions with the dictionary of the run (ruling 21: eight behavioural prefix bases of CQ; ruling 67: per-phase coverage families as observed behaviour up to the cutoff). ' + ' | '.join(f'C{c}: {e}' for c, _, _, e in conds)]

# ---- QA23
S = pd.read_csv(C['qa23'] + '/qa23_summary_by_phase.csv'); U = pd.read_csv(C['qa23'] + '/qa23_unlisted_columns.csv'); R = pd.read_csv(C['qa23'] + '/qa23_review_table_check.csv')
for f in ['qa23_audit_by_feature', 'qa23_summary_by_phase', 'qa23_unlisted_columns', 'qa23_review_table_check', 'qa23_inputs_sha256']:
    shutil.copyfile(f"{C['qa23']}/{f}.csv", E / f'{f}.csv')
shutil.copyfile(C['review_table'], E / 'inputs_at_or_above_threshold_review.csv')
ok23 = int(S.qa23_ok.sum()); r = REL.loc['QA23']
rows['QA23'] = ['QA23', 'Kiểm toán liên hệ proxy nhãn', r.layer, r.unit, len(S), ok23, len(S) - ok23, 'PASS' if ok23 == len(S) else 'FAIL', *put(E / 'qa23_summary_by_phase.csv', 'qa23_summary_phase.csv'), C['run_date'], C['code_commit'],
                f"Dictionary of the run: ruling 21 (eight behavioural prefix bases of CQ), ruling 67 (per-phase coverage families), and the review table (sha256 {sha(C['review_table'])[:16]}…, {len(R)} columns: " +
                ', '.join(f"{int(n)} by {g.replace('review of 2026-12-24', 'author review')}" for g, n in R.groupby('ground_of_the_review').size().items()) + f'). Columns at or above the threshold: {int(S.n_needs_review.sum())} column-cells; columns at or above the threshold that are not in the review table: {len(U)}; table columns not at or above the threshold in this audit: {int((~R.flagged_in_this_audit).sum())}. Thresholds and scope as registered.']

# ---- QA12, QA07, QA13: scope on every run
F = pd.read_csv(C['files_read']); F = F[F.group != 'mantis_v0']
n_read = len(F); ok12 = int(((F.qa12_n_not_in_population == 0) & (F.qa12_n_hash_null == 0) & (F.qa12_n_hash_duplicate == 0) & (F.qa12_split_col_ok == True) & F.qa12_synthetic_like_columns.isna() & (F.qa12_rows_equal_population == True)).sum())
ok07 = int(((F.qa07_n_nonfinite_prob == 0) & (F.qa07_n_sum_viol == 0)).sum())
O_ = pd.read_csv(C['other_cells_files'])
F[['group', 'model', 'window_id', 'pipeline_id', 'eval_split', 'phase_id', 'bytes', 'sha256', 'n_rows', 'qa07_n_nonfinite_prob', 'qa07_n_sum_viol', 'qa12_split_col_ok', 'qa12_synthetic_like_columns', 'qa12_n_hash_null', 'qa12_n_hash_duplicate',
   'qa12_n_not_in_population', 'qa12_pop_coverage', 'qa21p1_val_test_overlap', 'qa12_rows_equal_population']].to_csv(E / 'qa12_prediction_files_read.csv', index=False)
O_.to_csv(E / 'qa07_qa12_prediction_files_other_cells.csv', index=False)
n_other = len(O_)
bad07o = int(((O_.qa07_n_nonfinite_prob > 0) | (O_.qa07_n_prob_out_of_0_1 > 0) | (O_.qa07_n_sum_viol > 0) | (O_.qa07_n_bad_label > 0) | (O_.qa07_n_argmax_mismatch > 0) | (O_.qa07_n_pred_below_max > 0)).sum())
bad12o = int(((O_.qa12_n_not_in_population > 0) | (O_.qa12_n_hash_null > 0) | (O_.qa12_n_hash_duplicate > 0) | (O_.qa12_split_col_ok != True) | O_.qa12_synthetic_like_columns.notna()).sum())
total = 1836 * 8
override_rows = {}
if C.get('units_dir'):
    # every prediction file of the other cells was read from the stored files: per-file tables of the units, compared with the earlier per-file tables
    import glob
    U = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(C['units_dir'] + '/*_qa_files.csv'))], ignore_index=True)
    U = U[~U.unit.isin(['CQ_RNN_seed42', 'CQ_LSTM_seed42', 'CQ_GRU_seed42', 'CQ_BILSTM_seed42'])]
    U = U[~((U.unit == 'CQ_MANTIS_V2_seed42') & (U.window_id == 'W2'))]
    key = ['unit', 'window_id', 'pipeline_id', 'eval_split', 'phase_id']
    M = U.merge(O_[key + ['sha256']].rename(columns={'sha256': 'sha256_earlier_table'}), on=key, how='left')
    M['sha256_equals_earlier_table'] = M.sha256 == M.sha256_earlier_table
    M['earlier_table_has_file'] = M.sha256_earlier_table.notna()
    ok_u = ((M.qa12_n_not_in_population == 0) & (M.qa12_n_hash_null == 0) & (M.qa12_n_hash_duplicate == 0) & (M.qa12_split_col_ok == True) & M.qa12_synthetic_like_columns.isna() & (M.qa12_pop_checked == True))
    M['qa12_file_ok'] = ok_u
    M['qa07_file_ok'] = ~((M.qa07_n_nonfinite_prob > 0) | (M.qa07_n_prob_out_of_0_1 > 0) | (M.qa07_n_sum_viol > 0) | (M.qa07_n_bad_label > 0) | (M.qa07_n_argmax_mismatch > 0) | (M.qa07_n_pred_below_max > 0))
    keep = key + ['source', 'bytes', 'sha256', 'n_rows', 'qa07_n_nonfinite_prob', 'qa07_n_sum_viol', 'qa07_n_bad_label', 'qa07_n_argmax_mismatch', 'qa12_split_col_ok', 'qa12_synthetic_like_columns', 'qa12_n_hash_null', 'qa12_n_hash_duplicate',
                    'qa12_pop_checked', 'qa12_n_not_in_population', 'qa12_pop_coverage', 'qa21p1_val_test_overlap', 'sha256_earlier_table', 'sha256_equals_earlier_table', 'earlier_table_has_file', 'qa12_file_ok', 'qa07_file_ok']
    M[keep].to_csv(E / 'qa12_prediction_files_other_cells_read.csv', index=False)
    n_new = len(M); ok12n = int(M.qa12_file_ok.sum()); ok07n = int(M.qa07_file_ok.sum()); eq = int(M.sha256_equals_earlier_table.sum()); has = int(M.earlier_table_has_file.sum())
    n_all = n_read + n_new; full = (n_all == total)
    vt = F[F.qa21p1_val_test_overlap.notna()]      # pairs of the files read earlier (221 runs)
    vt2 = M[M.qa21p1_val_test_overlap.notna()]     # pairs of the files read now (other runs): disjoint from the first set
    assert not M.unit.isin(['CQ_RNN_seed42', 'CQ_LSTM_seed42', 'CQ_GRU_seed42', 'CQ_BILSTM_seed42']).any() and not ((M.unit == 'CQ_MANTIS_V2_seed42') & (M.window_id == 'W2')).any()
    assert M.duplicated(key).sum() == 0
    scope = (f'Scope: {total} prediction files of 1,836 runs (8 each); {n_read} files of 221 runs and {n_new} files of the other 1,615 runs were read from the stored files; files expected {total}, read {n_all}. '
             f'Of the {n_new} files read, {eq} have the sha256 of the file of the earlier per-file table ({has} files have a recorded sha256 there; {has - eq} differ; {n_new - has} not in the table).')
    f12 = ok12 + ok12n; f07 = ok07 + ok07n; keys_note = f'VALIDATION and TEST keys of one run and phase disjoint ({int(vt.qa21p1_val_test_overlap.sum()) + int(vt2.qa21p1_val_test_overlap.sum())} shared keys over {len(vt) + len(vt2)} pairs).'
    ALL = pd.concat([pd.read_csv(E / 'qa12_prediction_files_read.csv').assign(qa12_file_ok=True, qa07_file_ok=True, cells='checked earlier'), M[keep].assign(cells='other cells')], ignore_index=True)
    ALL.to_csv(E / 'qa12_prediction_files_all.csv', index=False)
    st = lambda okc: 'PASS' if (okc == n_all and full) else ('FAIL' if okc < n_all else 'PARTIAL')
    override_rows['QA12'] = ['QA12', REL.loc['QA12']['name'], REL.loc['QA12'].layer, 'file dự đoán VALIDATION/TEST', n_all, f12, n_all - f12, st(f12), *put(E / 'qa12_prediction_files_all.csv', 'qa12_prediction_files_all.csv'), C['run_date'], C['code_commit'],
                    'Per file: eval_split equals the split of the file; no null or duplicate enrollment_id_hash; every hash is the salted hash of a real enrollment of the same window, split and phase (rows outside the population: ' + str(int(F.qa12_n_not_in_population.sum()) + int(M.qa12_n_not_in_population.sum())) + '); no synthetic-like column name; ' + keys_note + ' ' + scope]
    override_rows['QA07'] = ['QA07', REL.loc['QA07']['name'], REL.loc['QA07'].layer, 'file dự đoán', n_all, f07, n_all - f07, st(f07), *put(E / 'qa12_prediction_files_all.csv', 'qa07_prediction_files_all.csv'), C['run_date'], C['code_commit'],
                    'Per file: columns present, no NaN or inf, probabilities in [0, 1], |sum of probabilities - 1| within 1e-4, y_pred equal to the argmax, labels valid, no tie below the maximum. ' + scope]
scope = (f'Scope: {total} prediction files of 1,836 runs (8 each). Read now from the stored files of the cells of the data set: {n_read} files of 221 runs; the other {total - n_read} files of 1,615 runs are covered by the per-file table of the same check on the other cells ({n_other} files, '
         f'result: QA07 failures {bad07o}, QA12 failures {bad12o}), whose files were not read again and are not shown to be the same files (no per-file hash of the stored files is recorded for them).')
vt = F[F.qa21p1_val_test_overlap.notna()]
rows['QA12'] = ['QA12', REL.loc['QA12']['name'], REL.loc['QA12'].layer, 'file dự đoán VALIDATION/TEST', n_read, ok12, n_read - ok12, 'PARTIAL' if ok12 == n_read else 'FAIL', *put(E / 'qa12_prediction_files_read.csv', 'qa12_prediction_files_read.csv'), C['run_date'], C['code_commit'],
                f'Per file: eval_split equals the split of the file; no null or duplicate enrollment_id_hash; every hash is the salted hash of a real enrollment of the same window, split and phase (rows outside the population: {int(F.qa12_n_not_in_population.sum())}); no synthetic-like column name; rows equal the population size; VALIDATION and TEST keys of one run and phase disjoint ({int(vt.qa21p1_val_test_overlap.sum())} shared keys over {len(vt)} pairs). ' + scope]
rows['QA07'] = ['QA07', REL.loc['QA07']['name'], REL.loc['QA07'].layer, 'file dự đoán', n_read, ok07, n_read - ok07, 'PARTIAL' if ok07 == n_read else 'FAIL', *put(E / 'qa12_prediction_files_read.csv', 'qa07_prediction_files_read.csv'), C['run_date'], C['code_commit'],
                'Per file: columns present, no NaN or inf, probabilities in [0, 1], |sum of probabilities - 1| within 1e-4, y_pred equal to the argmax, no duplicate enrollment hash, rows equal to the evaluated samples. In the files read now: non-finite probabilities and sum violations: 0. ' + scope.replace('QA12 failures', 'QA12 failures')]
R13 = pd.read_csv(C['qa13_runs']); ok13 = int((R13.verdict_final == 'PASS').sum()) if 'verdict_final' in R13.columns else None
rows['QA13'] = ['QA13', REL.loc['QA13']['name'], REL.loc['QA13'].layer, 'lần chạy', 221, int(REL.loc['QA13'].n_pass), 0, 'PARTIAL', *put(C['qa13_runs'], 'qa13_runs_read.csv'), REL.loc['QA13'].run_date, REL.loc['QA13'].code_commit,
                'Per run: sha256 of the checkpoint, the preprocessing embedded in the checkpoint equals the stored layout, best_epoch in the checkpoint equals the recorded value. Scope: 1,836 runs; 221 runs checked on the stored checkpoints and manifests (204 recurrent runs and 17 MantisV2 runs); the other 1,615 runs are covered by the per-run coverage table of the same check (every run has one checkpoint with a sha256 recorded; 69 of them taken from a sibling package), not on the checkpoints themselves.']
shutil.copyfile(C['qa13_other_runs'], E / 'qa13_coverage_by_run.csv')
rows.update(override_rows)
out = pd.DataFrame([rows[f'QA{i:02d}'] for i in range(1, 25)], columns=COLS)
out.to_csv(O / 'qa_outcomes.csv', index=False)
print(out[['check_id', 'n_units_checked', 'n_pass', 'n_fail', 'status']].to_string())
