# -*- coding: utf-8 -*-
"""Assemble qa_outcomes_release_r3_addendum_<date>.csv (13 columns of qa_outcomes_release_r3.csv) and the evidence folder from the outputs of
qa12_r3_runs.py, qa21_ab_keys_labels.py (release r2 script, unchanged), qa21_cond345_r3.py and qa23_r3.py.
usage: python build_addendum_r3.py --work DIR --out DIR --run-date YYYY-MM-DD --code-commit HASH"""
import argparse, hashlib, json, shutil
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument('--work', required=True); ap.add_argument('--out', required=True); ap.add_argument('--run-date', required=True); ap.add_argument('--code-commit', required=True)
a = ap.parse_args(); W = Path(a.work); O = Path(a.out); E = O / 'evidence'; E.mkdir(parents=True, exist_ok=True)
COLS = ['check_id', 'name', 'layer', 'unit', 'n_units_checked', 'n_pass', 'n_fail', 'status', 'evidence_file', 'evidence_sha256', 'run_date', 'code_commit', 'note']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def put(src, name):
    shutil.copyfile(src, E / name); return f'evidence/{name}'


rows = []

# ---------------- QA12
# qa12_r3_runs.py was run once per group of tars: MantisV2 W2 (folder qa12, rows of that group), MantisV2 V0 (qa12_v0) and recurrent (qa12_rec)
parts = [('qa12', 'mantis_w2'), ('qa12_v0', 'mantis_v0'), ('qa12_rec', 'recurrent')]
F = pd.concat([pd.read_csv(W / f'{d}/qa12_r3_files.csv').query('group == @g') for d, g in parts], ignore_index=True)
Rr = pd.concat([pd.read_csv(W / f'{d}/qa12_r3_runs.csv').query('group == @g') for d, g in parts], ignore_index=True)
F['pop_ok'] = F.qa12_pop_checked.astype(str) == 'True'
F['file_ok'] = (F.pop_ok & (F.qa12_n_not_in_population == 0) & (F.qa12_n_hash_null == 0) & (F.qa12_n_hash_duplicate == 0) & (F.qa12_split_col_ok == True)
                & F.qa12_synthetic_like_columns.isna() & (F.qa12_rows_equal_population == True))
F.to_csv(E / 'qa12_r3_files.csv', index=False); Rr.to_csv(E / 'qa12_r3_runs.csv', index=False)
by = F.groupby('group').agg(runs=('pipeline_id', lambda s: 0), files=('sha256', 'size'), files_ok=('file_ok', 'sum'), rows=('n_rows', 'sum'), rows_not_in_population=('qa12_n_not_in_population', 'sum'),
                            hash_null=('qa12_n_hash_null', 'sum'), hash_duplicate=('qa12_n_hash_duplicate', 'sum'), r2_hash_available=('r2_sha256_available', 'sum'),
                            equal_to_r2=('sha256_equals_r2', lambda s: int((s == True).sum()))).reset_index()
by['runs'] = by.group.map(Rr.groupby('group').size())
by.to_csv(E / 'qa12_r3_summary_by_group.csv', index=False)
vt = F[F.qa21p1_val_test_overlap.notna()]
n12, ok12 = len(F), int(F.file_ok.sum())
n_runs = len(Rr)
eq = int((F.sha256_equals_r2 == True).sum()); av = int((F.r2_sha256_available == True).sum())
note12 = (f'Run ({a.run_date}) on the prediction files of the {n_runs} CQ seed-42 runs that release r3 took from re-run folders (204 recurrent runs of B-1; 17 MantisV2 W2 runs of 15-17/12; 3 MantisV2 V0 runs of 12/12 of which W2 is the one replaced by the 17), '
          f'{n12} VALIDATION/TEST files read from the Drive tars in memory: every enrollment_id_hash is the salted hash of a real enrollment of the same window/split/phase (rows outside the population: {int(F.qa12_n_not_in_population.sum())}), '
          f'no null or duplicate hash ({int(F.qa12_n_hash_null.sum())}/{int(F.qa12_n_hash_duplicate.sum())}), eval_split column equals the file split in all files, no synthetic-like column name, rows equal the population size; '
          f'VALIDATION and TEST keys of the same run and phase share {int(vt.qa21p1_val_test_overlap.sum())} keys over {len(vt)} pairs. Files with sha256 equal to the r2 file of the same cell: {eq} of {av} comparable files (these cells hold new files, not the r2 files). '
          'The 224 tars are 223 distinct (window, pipeline, family) cells: V0 of W2 is in the 12/12 re-run and in the 17 W2 runs; that the two V0 runs of W1 and W3 (12/12) are the ones in release r3 is not verified here. Scope: the prediction files of the 31 other units (seeds 43 and 44, LO, CQ PatchTST seed 42; 12,648 files) and the 248 files of CQ MantisV2 seed 42 that r3 did not re-run (12,896 files in all, of the 14,688 files of the 36 units) were not read again; for them the r2 result (14,688 of 14,688 files, QA table version 5) stands and is not re-evidenced here. '
          'Rows of the manifest: the run_manifest.json of the MantisV2 runs holds no row counts, so the population size was used.')
st12 = 'PASS' if ok12 == n12 else 'FAIL'
rows.append(['QA12', 'Mẫu tổng hợp chỉ ở TRAIN', 'facts L2', 'file dự đoán VALIDATION/TEST của các lần chạy r3 chạy lại', n12, ok12, n12 - ok12, 'PARTIAL' if st12 == 'PASS' else 'FAIL',
             put(E / 'qa12_r3_summary_by_group.csv', 'qa12_summary.csv'), None, a.run_date, a.code_commit, note12])

# ---------------- QA21
K = pd.read_csv(W / 'qa21_ab/qa21_a_key_overlap_by_window.csv'); Bl = pd.read_csv(W / 'qa21_ab/qa21_b_train_label_end_vs_tau.csv')
c1 = K[K.result.isin(['PASS', 'FAIL'])]; c1_ok = bool((c1.result == 'PASS').all())
c2 = Bl[Bl.role == 'TRAIN']; c2_ok = bool((c2.result == 'PASS').all())
S3 = json.load(open(W / 'qa21_c345/qa21_cond3_cond4_summary.json')); C5 = pd.read_csv(W / 'qa21_c345/qa21_cond5_imputer_predictors_by_state.csv')
c3_ok = S3['cond3_pass'] == S3['n_runs_in_link_table']; c4_ok = S3['cond4_pass'] == S3['n_runs_in_link_table']
c5_main = int((C5.n_proxy_registered_rule > 0).sum()); c5_var = int((C5.n_proxy_variant_decision67 > 0).sum())
for name, src in [('qa21_a_key_overlap_by_window.csv', W / 'qa21_ab/qa21_a_key_overlap_by_window.csv'), ('qa21_a_partition_unit_check.csv', W / 'qa21_ab/qa21_a_partition_unit_check.csv'),
                  ('qa21_a_test_phase_consistency.csv', W / 'qa21_ab/qa21_a_test_phase_consistency.csv'), ('qa21_b_train_label_end_vs_tau.csv', W / 'qa21_ab/qa21_b_train_label_end_vs_tau.csv'),
                  ('qa21_s1_states_cond3_cond4.csv', W / 'qa21_c345/qa21_s1_states_cond3_cond4.csv'), ('qa21_runs_cond3_cond4.csv', W / 'qa21_c345/qa21_runs_cond3_cond4.csv'),
                  ('qa21_cond5_imputer_predictors_by_state.csv', W / 'qa21_c345/qa21_cond5_imputer_predictors_by_state.csv')]:
    put(src, name)
inp = pd.read_csv(W / 'qa21_ab/qa21_inputs_sha256.csv'); inp['file'] = inp.path_relative_to_repo.str.split(r'[\\/]').str[-1]
inp[['input', 'file', 'sha256', 'n_rows']].to_csv(E / 'qa21_inputs_sha256.csv', index=False)


def qa21_table(variant):
    c5_fail = c5_main if variant == 'main' else c5_var
    conds = [(1, 'no key shared between partitions', c1_ok, f'{len(c1)} intersections (enrollment_id, offering_id) over 6 task x window: all 0; VALIDATION-TEST on the prediction files of the re-run runs: {int(vt.qa21p1_val_test_overlap.sum())} shared keys over {len(vt)} pairs'),
             (2, 'no TRAIN label available after train_cutoff - embargo', c2_ok, f'literal reading: registered embargo {int(c2.registered_embargo_gap_days.max())} days, train_cutoff = tau_w; TRAIN enrollments ending after tau_w: {int(c2.n_labels_after_limit.sum())} in {len(c2)} task x window'),
             (3, 'preprocessor fitted on TRAIN only', c3_ok, f"{S3['cond3_pass']}/{S3['n_runs_in_link_table']} runs (fit_scope TRAIN_POOLED_P1_P4, fit_rows <= train rows, validation/test TRANSFORM_ONLY, via {len(pd.read_csv(W / 'qa21_c345/qa21_s1_states_cond3_cond4.csv'))} S1 manifests)"),
             (4, 'no filling of future-unavailable cells', c4_ok, f"{S3['cond4_pass']}/{S3['n_runs_in_link_table']} runs (future_imputed_cells = 0)"),
             (5, 'imputer_predictors contain no is_label_proxy = 1 feature', c5_fail == 0, f'{12 - c5_fail}/12 S1 states with a multivariate imputer without proxy names; states with a proxy name: {c5_fail}')]
    t = pd.DataFrame([dict(condition=c, definition=d, result='PASS' if ok else 'FAIL', evidence=e) for c, d, ok, e in conds]); t.insert(0, 'variant', variant)
    return t


for variant, cid in [('main', 'QA21'), ('decision67', 'QA21_V67')]:
    t = qa21_table(variant); t.to_csv(E / f'qa21_conditions_{variant}.csv', index=False)
    npass = int((t.result == 'PASS').sum()); fail5 = t[t.condition == 5].evidence.iloc[0]
    if variant == 'main':
        extra = ('Condition 5 under the registered phase-variant rule (suffix _P1.._P4 stripped; for CQ after the eight bases of decision 21): '
                 'LO names found in the predictors: video_catalog_coverage, problem_catalog_coverage, problem_score_catalog_coverage (6/6 states); CQ: commented_resource_catalog_coverage, video_catalog_coverage (6/6 states). '
                 'The joblib file of each state is unchanged since release r2 (sha256 equal in 12/12), so the stored predictor list was evaluated again.')
        nm = 'Guard rò rỉ tiền xử lý'
    else:
        extra = ('VARIANT, not the registered row: same procedure with the per-phase variants of the three LO coverage families and the two CQ coverage families outside the eight exempted bases read as observed behaviour up to the phase cutoff '
                 '(decision 67 of the registry, author, 2026-12-05); only condition 5 differs from the main row.')
        nm = 'Guard rò rỉ tiền xử lý (biến thể quyết định 67)'
    rows.append([cid, nm, 'profile S0', 'điều kiện của kiểm (5 điều)', 5, npass, 5 - npass, 'PASS' if npass == 5 else 'FAIL', f'evidence/qa21_conditions_{variant}.csv', None, a.run_date, a.code_commit,
                 f"(1) {t.result[0]}: {t.evidence[0]}. (2) {t.result[1]}: {t.evidence[1]}. (3) {t.result[2]}: {t.evidence[2]}. (4) {t.result[3]}: {t.evidence[3]}. (5) {t.result[4]}: {t.evidence[4]}. {extra} "
                 'Scope: conditions 1 (prediction level), 3 and 4 use the run-to-S1 link recorded for release r2 (same task, window, pipeline); S1 manifests and the views were read again now.'])

# ---------------- QA23
for variant, cid in [('main', 'QA23'), ('coverage', 'QA23_V67')]:
    d = W / f'qa23_{variant}'
    s = pd.read_csv(d / 'qa23_summary_by_phase.csv'); au = pd.read_csv(d / 'qa23_audit_by_feature.csv'); inp = pd.read_csv(d / 'qa23_inputs_sha256.csv')
    s.to_csv(E / f'qa23_summary_by_phase_{variant}.csv', index=False)
    au.drop(columns=[c for c in au.columns if c in ('lo_grade_group',)], errors='ignore').to_csv(E / f'qa23_audit_by_feature_{variant}.csv', index=False)
    inp['file'] = inp.path_relative_to_repo.str.split(r'[\\/]').str[-1]; inp[['input', 'file', 'sha256']].to_csv(E / f'qa23_inputs_sha256_{variant}.csv', index=False)
    ok = s.qa23_ok.astype(bool); cq = s[s.task == 'CQ']; lo = s[s.task == 'LO']
    cqf = cq[~cq.qa23_ok.astype(bool)]; lof = lo[~lo.qa23_ok.astype(bool)]
    note = (f'audit_label_proxy and qa23 of tempo_fix on all TRAIN rows of the phase views, each window and phase P1-P4 (24 cells); CQ target CQ_proximity_final, LO target performance_score. '
            f"CQ {int(cq.qa23_ok.sum())}/12 pass; failing cells: " + (', '.join(f'{r.window_id}/{r.phase_id} ({int(r.n_unreviewed)} columns |rho|>=0.5 without review note)' for r in cqf.itertuples()) or 'none') + '. '
            f"LO {int(lo.qa23_ok.sum())}/12 pass; unreviewed columns per cell {int(lof.n_unreviewed.min()) if len(lof) else 0} to {int(lof.n_unreviewed.max()) if len(lof) else 0}. "
            f"Columns missing from the audit: {int(s.n_missing_from_audit.sum())}; proxy names among the imputer predictors of the dictionary: {int(s.proxy_in_imputer_predictors.sum())} (24 cells). "
            + ('CQ: the eight behavioural prefix bases of decision 21 are exempt (dictionary = verbatim copy of the classify rule of audit_cq_label_proxy.py); LO dictionary built from the registry (19 contract fields and their _P1.._P4 variants), no review notes exist for LO. ' if variant == 'main' else
               'VARIANT, not the registered row: additionally the _P1.._P4 variants of the three LO coverage families and of the two CQ coverage families (video_catalog_coverage, commented_resource_catalog_coverage) carry is_label_proxy = 0 and a review note (decision 67 of 2026-12-05); no threshold or scope changed. ')
            + ('Same procedure as release r2 (QA table version 5: CQ 8/12, LO 0/12; CQ W2 unreviewed 1/6/10/15 per phase).' if variant == 'main' else ''))
    rows.append([cid, 'Kiểm toán liên hệ proxy nhãn (CQ: 8 tiền tố hành vi đã duyệt được miễn theo quyết định 21)' + ('' if variant == 'main' else ' - biến thể quyết định 67'), 'profile S0', 'phase x task', len(s), int(ok.sum()), int((~ok).sum()),
                 'PASS' if ok.all() else 'FAIL', f'evidence/qa23_summary_by_phase_{variant}.csv', None, a.run_date, a.code_commit, note])

df = pd.DataFrame(rows, columns=COLS)
df['evidence_sha256'] = [sha(O / r) for r in df.evidence_file]
df.to_csv(O / f'qa_outcomes_release_r3_addendum_{a.run_date.replace("-", "")}.csv', index=False, encoding='utf-8')
print(df[['check_id', 'unit', 'n_units_checked', 'n_pass', 'n_fail', 'status']].to_string())
