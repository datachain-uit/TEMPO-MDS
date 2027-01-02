# -*- coding: utf-8 -*-
"""Assemble qa_outcomes.csv (24 rows, 13 columns) and its evidence folder.
Every count of every row (n_units_checked, n_pass, n_fail, status) is computed here from an evidence file of the folder:
  QA21, QA23            runs of qa21_keys_labels.py, qa21_conditions.py and qa23_final.py;
  QA07, QA12            one per-file table of all prediction files (qa12_runs.py with --qa07-only gives the QA07 columns of the files read from the run archives; qa_pred_audit.py the others);
  QA13                  per-run tables of the stored checkpoints and the per-run coverage table of the other runs;
  QA02, QA03, QA04, QA06, QA08, QA10, QA19, QA24   recomputed from the two tables of the data set and the column dictionary (summaries next to the stored violation lists);
  QA01, QA05, QA09, QA11, QA14, QA15, QA17, QA18, QA20, QA22   the counts are read from the stored output of the check (copied with the transformations listed in EVIDENCE_INDEX.csv);
                        the figures quoted in the notes of these rows are those recorded with the stored output and are not recomputed.
The counts of a row are compared with the row of the table of the data set recorded before (REL); rows that differ are written to evidence/differences_from_release_table.csv with the reason.
usage: python build_qa_outcomes.py --cfg CFG.json --out DIR
Optional config keys for QA16: qa16_evidence (the output table of qa16_record_integrity.py), qa16_run_date, qa16_code_commit; without qa16_evidence the QA16 row stays NOT_RUN."""
import argparse, glob, hashlib, json, re, shutil
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq

ap = argparse.ArgumentParser(); ap.add_argument('--cfg', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
C = json.load(open(a.cfg, encoding='utf-8')); O = Path(a.out); E = O / 'evidence'; E.mkdir(parents=True, exist_ok=True)
COLS = ['check_id', 'name', 'layer', 'unit', 'n_units_checked', 'n_pass', 'n_fail', 'status', 'evidence_file', 'evidence_sha256', 'run_date', 'code_commit', 'note']
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
REL = pd.read_csv(C['previous_table']).set_index('check_id')
RD = Path(C['release_dir'])
SEED_LEVEL = RD / 'meta_dataset_seed_level.parquet'; SEED_AGG = RD / 'meta_dataset_seed_agg.parquet'
SH_L, SH_A = sha(SEED_LEVEL), sha(SEED_AGG)
rows, INDEX, DIFF_OK = {}, [], {}
STORED = Path(C['reuse_dir'])
F = lambda n: f'{int(n):,}'


def neutral_ground(x):   # neutral label of a ground named in the review table: no date and no number of a ruling
    x = str(x)
    if re.match(r'^review of \d{4}-\d{2}-\d{2}$', x): return 'author review'
    return re.sub(r'\s*\(ruling \d+\)', '', x)


def commit_of(x):
    m = re.match(r'\s*([0-9a-f]{7,40})\b', str(x)); return m.group(1) if m else ''


def base(p):
    return re.split(r'[\\/]', str(p))[-1]


def idx(file, source_sha, transformation):
    INDEX.append(dict(file=f'evidence/{file}', sha256=sha(E / file), source_sha256=source_sha, transformation=transformation))
    return f'evidence/{file}', sha(E / file)


def put_file(src, name, source_sha=None):
    shutil.copyfile(src, E / name); return idx(name, source_sha or sha(src), 'none')


def put_df(df, name, source_sha, note):
    df.to_csv(E / name, index=False); return idx(name, source_sha, note)


def put_json(obj, name, source_sha, note):
    (E / name).write_text(json.dumps(obj, indent=1), encoding='utf-8'); return idx(name, source_sha, note)


def stored(cid, fn):
    src = STORED / fn; assert sha(src) == REL.loc[cid].evidence_sha256, (cid, 'stored evidence sha256 differs from the recorded value'); return src


# =============================== tables of the data set =================================
DIC = pd.read_csv(RD / 'meta_column_dictionary.csv')
SCHEMA = pq.ParquetFile(SEED_LEVEL).schema.names
N_ROWS = pq.ParquetFile(SEED_LEVEL).metadata.num_rows
q3 = pd.read_csv(STORED / 'QA03_detail.csv'); q4 = pd.read_csv(STORED / 'QA04_detail.csv'); q2 = pd.read_csv(STORED / 'QA02_detail.csv')
EXT = [c for c in ['s_eff_after', 's_eff_before', 's_eff_definition_version', 's_eff_train_source', 's_eff_observed_rate', 's_eff_availability_rate', 's_leak_probe_fit_once', 'probe_seed', 'probe_fit_rows', 'time_train_s_after',
                   'time_run_total_s_after', 'time_train_s_before', 'time_run_total_s_before', 'energy_gpu_run_kwh_after', 'energy_gpu_run_kwh_before', 'param_count_total', 'param_count_trainable', 'model_tier', 'variant_role'] if c in SCHEMA]
need8 = [f'{p}n_cells_{x}' for p in ('tr_', 'ev_', 'trpool_', 'evpool_') for x in ('total', 'unavailable', 'structural_absence', 'observed_eligible', 'observed_value', 'observed_missing', 'observed_zero')]
m3 = list(q3.metric); m4 = list(q4.metric)
use = set(need8 + EXT + ['run_id_after', 'task', 'model_name', 'seed', 'window_id', 'eval_split', 'pipeline_id', 'phase_id', 'subgroup_axis', 'confusion_matrix', 'per_class_support', 'c0_support', 'c1_support', 'c2_support', 'n_eval_samples'])
use |= {f'{m}{s}' for m in m3 for s in ('_after', '_before', '_delta')} | {f'{m}{s}' for m in m4 for s in ('_delta', '_delta_imp', '_delta_bal')}
T = pq.read_table(SEED_LEVEL, columns=sorted(c for c in use if c in SCHEMA)).to_pandas()

# QA03 / QA04: evaluable cells (every term non-null) and violations
r3_ = []
for m in m3:
    a_, b_, d_ = T[m + '_after'], T[m + '_before'], T[m + '_delta']; ok = a_.notna() & b_.notna() & d_.notna()
    r3_.append(dict(metric=m, cells_evaluable=int(ok.sum()), cells_full_grid=N_ROWS, n_violations=int((ok & ((a_ - b_ - d_).abs() > 1e-12)).sum())))
Q3 = pd.DataFrame(r3_)
r4_ = []
for m in m4:
    d_, i_, b_ = T[m + '_delta'], T[m + '_delta_imp'], T[m + '_delta_bal']; ok = d_.notna() & i_.notna() & b_.notna()
    r4_.append(dict(metric=m, cells_evaluable=int(ok.sum()), cells_full_grid=N_ROWS, n_violations=int((ok & ((d_ - i_ - b_).abs() > 1e-12)).sum())))
Q4 = pd.DataFrame(r4_)
# QA08
ident = []
for p in ('tr_', 'ev_', 'trpool_', 'evpool_'):
    cols = [f'{p}n_cells_observed_eligible', f'{p}n_cells_observed_value', f'{p}n_cells_observed_missing']
    ok = T[cols].notna().all(axis=1)
    ident.append(dict(identity=f'{p}n_cells_observed_eligible = {p}n_cells_observed_value + {p}n_cells_observed_missing', rows_evaluated=int(ok.sum()), n_violations=int((ok & (T[cols[0]] != T[cols[1]] + T[cols[2]])).sum()), rows_with_a_null_term=int((~ok).sum())))
for p in ('tr_', 'ev_'):
    cols = [f'{p}n_cells_total', f'{p}n_cells_unavailable', f'{p}n_cells_structural_absence', f'{p}n_cells_observed_eligible']
    ok = T[cols].notna().all(axis=1)
    ident.append(dict(identity=f'{p}n_cells_total = unavailable + structural_absence + observed_eligible', rows_evaluated=int(ok.sum()), n_violations=int((ok & (T[cols[0]] != T[cols[1]] + T[cols[2]] + T[cols[3]])).sum()), rows_with_a_null_term=int((~ok).sum())))
    cols = [f'{p}n_cells_observed_value', f'{p}n_cells_observed_zero']
    ok = T[cols].notna().all(axis=1)
    ident.append(dict(identity=f'{p}n_cells_observed_value >= {p}n_cells_observed_zero', rows_evaluated=int(ok.sum()), n_violations=int((ok & (T[cols[0]] < T[cols[1]])).sum()), rows_with_a_null_term=int((~ok).sum())))
Q8 = pd.DataFrame(ident); Q8['table_rows'] = N_ROWS
# QA06
cm_null = T.confusion_matrix.isna(); pcs = T.per_class_support.dropna()
pcs_sum = pcs.map(lambda s: float(np.sum(json.loads(s)))); pcs_bad = int((pcs_sum != T.loc[pcs.index, 'n_eval_samples']).sum())
nul = T[cm_null].groupby(['task', 'model_name', 'seed', 'subgroup_axis']).size().reset_index(name='rows')
q6d = pd.read_csv(STORED / 'QA06_detail.csv').set_index('item').value
Q6 = pd.DataFrame([dict(item='rows of the seed-level table', value=N_ROWS), dict(item='rows with a confusion_matrix', value=int((~cm_null).sum())), dict(item='rows with c0/c1/c2 support', value=int(T.c0_support.notna().sum())),
                   dict(item='rows with per_class_support', value=len(pcs)), dict(item='rows with per_class_support whose sum differs from n_eval_samples', value=pcs_bad),
                   dict(item='rows failing a test (stored list)', value=int(q6d['rows_failing_any_test']))] +
                  [dict(item=f'rows without confusion_matrix: {r.task} {r.model_name} seed {r.seed} {r.subgroup_axis}', value=int(r.rows)) for r in nul.itertuples()])
# QA10: ALL/ALL groups, support equal across the four phases
al = T[T.subgroup_axis == 'ALL']; g = al.groupby(['task', 'window_id', 'eval_split', 'model_name', 'seed', 'pipeline_id'])
gs = g[['c0_support', 'c1_support', 'c2_support']].nunique().max(axis=1); gn = g.phase_id.nunique()
units_in = al.groupby(['task', 'model_name', 'seed']).ngroups
Q10 = pd.DataFrame([dict(item='ALL/ALL groups (task, window, split, model, seed, pipeline)', value=int(len(gs))), dict(item='units with groups', value=int(units_in)),
                    dict(item='groups with four phases', value=int((gn == 4).sum())), dict(item='groups whose support differs across the phases', value=int((gs > 1).sum()))])
# QA19 / QA24 / QA02
roles = DIC.role.value_counts().to_dict()
Q19 = pd.DataFrame([dict(item='columns of the seed-level table', value=len(SCHEMA)), dict(item='rows of the column dictionary', value=len(DIC)), dict(item='columns present in the table and the dictionary', value=len(set(SCHEMA) & set(DIC.column_name))),
                    dict(item='columns without a role', value=int(DIC.role.isna().sum() + (DIC.role.astype(str).str.strip() == '').sum())), dict(item='columns with role UNASSIGNED', value=int((DIC.role == 'UNASSIGNED').sum()))] +
                   [dict(item=f'columns with role {k}', value=int(v)) for k, v in sorted(roles.items())])
gr = T.groupby('run_id_after')[EXT].nunique(dropna=False)
Q24 = pd.DataFrame([dict(column=c, n_runs=int(len(gr)), n_runs_with_more_than_one_value=int((gr[c] > 1).sum())) for c in EXT])
Q2 = pd.DataFrame([dict(item='rows of the seed-level table', value=N_ROWS), dict(item='tests', value=len(q2)), dict(item='sum of the violations over the tests', value=int(q2.n_violations.sum())), dict(item='tests with at least one violation', value=int((q2.n_violations > 0).sum()))])
del T

# =============================== stored outputs of the other checks =====================
def neutral_json(name, obj):
    if name == 'QA14_sanity.json':
        ren = {'new_run_rows': 'run_rows', 'rows_matched_with_05_12': 'rows_matched_with_earlier_run', 'violations_new_run': 'violations_run', 'violations_05_12': 'violations_earlier_run'}
        return {ren.get(k, k): v for k, v in obj.items() if k not in ('new_run_id', 'old_run_id', 'new_spark_version')}, 'keys renamed (run_rows, rows_matched_with_earlier_run, violations_*); run identifiers and library version removed'
    if name == 'qa22_summary.json':
        obj['tasks'] = {re.sub(r'registry_\d+', 'window_registry', k).replace('earlier_evidence', 'split_evidence_registry'): v for k, v in obj['tasks'].items()}
        return obj, 'task keys renamed (registry source names without dates)'
    if name == 'qa17_outcome.json':
        def walk(o):
            if isinstance(o, dict): return {(base(k) if re.search(r'[\\/]', str(k)) else k): walk(v) for k, v in o.items()}
            if isinstance(o, list): return [walk(x) for x in o]
            return base(o) if isinstance(o, str) and re.search(r'[\\/].*\.(csv|parquet|json)$', o) else o
        return walk(obj), 'keys and values that are file paths reduced to the file name'
    return obj, 'none'


def copy_stored(cid, fn):
    src = stored(cid, fn); s0 = sha(src)
    if fn.endswith('.json'):
        obj, tn = neutral_json(fn, json.load(open(src, encoding='utf-8'))); return put_json(obj, fn, s0, tn), obj
    return put_file(src, fn, s0), None


def row(cid, unit, n, npass, nfail, status, ev, note, run_date=None, commit=None, name=None):
    r = REL.loc[cid]
    rows[cid] = [cid, name or r['name'], r.layer, unit, int(n), int(npass), int(nfail), status, ev[0], ev[1], run_date if run_date is not None else r.run_date, commit if commit is not None else commit_of(r.code_commit), note]
    same = (int(r.n_units_checked), int(r.n_pass), int(r.n_fail), r.status) == (int(n), int(npass), int(nfail), status)
    DIFF_OK[cid] = same


def status_of(nfail): return 'PASS' if nfail == 0 else 'FAIL'


# QA01
ev, _ = copy_stored('QA01', 'QA01_detail.csv'); v = pd.read_csv(STORED / 'QA01_detail.csv').set_index('item').value
n = int(v['planned_cells_from_unit_packages']); nf = int(v['cells_missing_in_release'] + v['cells_not_planned'] + v['cells_duplicated'])
row('QA01', REL.loc['QA01'].unit, n, n - nf, nf, status_of(nf), ev, 'Method: reuse. Reads the two tables: planned cells = (task, model, seed) of the 36 units (1,836 runs) x windows W1-W3 x pipelines V0-V16 x phases P1-P4 x {VALIDATION, TEST} x 5 subgroups = 73,440; matched key by key with the seed-level table (73,440 rows, each key once), the manifest and the seed-aggregated table (24,480 rows). The number of runs comes from the unit summaries, independent of the tables.')
# QA02
put_file(stored('QA02', 'QA02_detail.csv'), 'QA02_detail.csv'); ev = put_df(Q2, 'qa02_summary.csv', sha(STORED / 'QA02_detail.csv'), 'computed from the table (denominators)')
nv = int(Q2.iloc[2].value)
row('QA02', 'rows', N_ROWS, N_ROWS - nv, nv, status_of(nv), ev, f'Method: reuse of the check, summary computed from the table. Reads the seed-level table: each row is paired with the V0 row of the same key (task, model, seed, window, phase, split, subgroup): run_id_before equals the run_id_after of V0; 71 metric groups before = V0 after (tolerance 1e-12, NULL pattern equal); 23 hyper-parameter, split-version, label and seen columns equal to the before row; run_id_imp_only matches the imputer-only row. {len(q2)} tests on {F(N_ROWS)} rows; violations: {nv}. QA02_detail.csv lists the violations per test; qa02_summary.csv gives the denominators.', C['run_date'], C['code_commit'])
# QA03 / QA04
put_file(stored('QA03', 'QA03_detail.csv'), 'QA03_detail.csv'); ev = put_df(Q3, 'qa03_summary.csv', sha(STORED / 'QA03_detail.csv'), 'computed from the table (evaluable cells per metric)')
n3 = int(Q3.cells_evaluable.sum()); v3 = int(Q3.n_violations.sum())
row('QA03', 'cells (row x metric) with after, before and delta present', n3, n3 - v3, v3, status_of(v3), ev, f'Method: reads the seed-level table: after - before = delta for 71 metrics, tolerance 1e-12, V0 delta = 0. Evaluable cells (after, before and delta all non-NULL): {F(n3)} of the full grid {F(Q3.cells_full_grid.sum())} (71 x {F(N_ROWS)}); NULL cells are not evaluated (the grid has {F(Q3.cells_full_grid.sum())} cells); violations {v3} (stored violation list: {int(q3.n_violations.sum())}).', C['run_date'], C['code_commit'])
put_file(stored('QA04', 'QA04_detail.csv'), 'QA04_detail.csv'); ev = put_df(Q4, 'qa04_summary.csv', sha(STORED / 'QA04_detail.csv'), 'computed from the table (evaluable cells per metric)')
n4 = int(Q4.cells_evaluable.sum()); v4 = int(Q4.n_violations.sum())
row('QA04', 'cells (row x metric) with delta, delta_imp and delta_bal present', n4, n4 - v4, v4, status_of(v4), ev, f'Method: reads the seed-level table: delta = delta_imp + delta_bal for the 15 metrics that have both parts, tolerance 1e-12. Evaluable cells (delta, delta_imp and delta_bal all non-NULL): {F(n4)} of the full grid {F(Q4.cells_full_grid.sum())} (15 x {F(N_ROWS)}); violations {v4} (stored violation list: {int(q4.n_violations.sum())}); cells with a NULL term are not evaluated.', C['run_date'], C['code_commit'])
# QA05 / QA15
ev, _ = copy_stored('QA05', 'QA05_QA15_unit_summary_aggregation.csv')
d5 = pd.read_csv(STORED / 'QA05_QA15_unit_summary_aggregation.csv'); d5['summary_json'] = d5.unit + '/summary.json'
ev5 = put_df(d5, 'QA05_QA15_unit_summary_aggregation.csv', sha(STORED / 'QA05_QA15_unit_summary_aggregation.csv'), 'column summary_json reduced to <unit>/summary.json')
okS = d5.unit_status.isin(['PASS', 'PASS_WITH_REPORTED_DIFFS']); pw = d5[d5.unit_status == 'PASS_WITH_REPORTED_DIFFS']
row('QA05', 'unit (ALL row recomputed from the predictions, compared with the facts table)', len(d5), int(okS.sum()), int((~okS).sum()), status_of(int((~okS).sum())), ev5,
    f'Scope: the ALL rows of the 36 units; subgroup rows use the same function on the same predictions and have no independent facts table. Method: reuse. Reads the facts of the 36 units and the sample-level predictions: the ALL row recomputed from the predictions is compared with the facts table, column by column, threshold 1e-6. In the evidence file {int((d5.unit_status == "PASS").sum())} units have unit_status PASS and {len(pw)} units ({", ".join(pw.unit)}) PASS_WITH_REPORTED_DIFFS; for these four the file shows {int(pw.n_columns_compared.iloc[0])} columns compared (the other units {int(d5[d5.unit_status == "PASS"].n_columns_compared.iloc[0])}), a largest difference of {pw.max_diff_all_columns.max():.2g}, no column above 1e-6 and the flag over_1e-6_only_report_only_columns = True. Both statuses count as pass. The evidence file is shared with QA15; its path column holds unit names only.')
nf15 = int(((d5.qa15_violations > 0) | (d5.hash_unmatched > 0) | (d5.no_salt_match_n > 0) | (d5.files_missing_n > 0) | (~d5.components_sha_in_release_manifest.astype(bool))).sum())
row('QA15', 'unit (task x model x seed; 1,836 runs)', len(d5), len(d5) - nf15, nf15, status_of(nf15), ev5,
    f'Scope: unit level (the table has no seen_offering column, so the seen flag is not checked on the rows of the table). Method: reuse. Reads the summaries of the 36 units ({int(d5.runs.sum()):,} runs): qa15_violations = {int(d5.qa15_violations.sum())} (seen_offering != 0 on the evaluation rows, computed from predictions and seen flags), hash_unmatched = {int(d5.hash_unmatched.sum())}, no missing salt ({int(d5.no_salt_match_n.sum())}) or file ({int(d5.files_missing_n.sum())}); {int(d5.components_sha_in_release_manifest.astype(bool).sum())}/36 subgroup component tables equal the sha256 recorded in the manifest. The evidence file is shared with QA05.')
# QA06
put_file(stored('QA06', 'QA06_detail.csv'), 'QA06_detail.csv'); ev = put_df(Q6, 'qa06_summary.csv', sha(STORED / 'QA06_detail.csv'), 'computed from the table (denominators)')
nf6 = int(q6d['rows_failing_any_test']); n6 = int(q6d['rows_total'])
nullrows = ', '.join(f'{r.model_name} {int(r.rows):,}' for r in nul.itertuples())
row('QA06', REL.loc['QA06'].unit, n6, n6 - nf6, nf6, status_of(nf6), ev,
    f'Scope: all {F(n6)} rows have at least one quantity to check; the ALL rows of the LO seed-42 recurrent units ({nullrows}; {F(int(cm_null.sum()))} rows) have no confusion_matrix, so for them only n_eval_samples is checked through the SEEN/UNSEEN split (3,264 matrix partition cells cannot be checked); {F(len(pcs))} rows have per_class_support (the stored violation list has no row for this test; recomputed from the table: {pcs_bad} rows whose sum differs from n_eval_samples). '
    'Method: reads the seed-level table: sum of confusion_matrix = n_eval_samples; sums of c*_support = n_eval_samples; row sums = support; column sums = predicted_count; SEEN + UNSEEN = ALL on the matrices and on n_eval_samples. 12,920 confusion_matrix cells are stored as numpy repr strings and were parsed with a regular expression. No sample-level predictions are read.', C['run_date'], C['code_commit'])
# QA08
put_file(stored('QA08', 'QA08_detail.csv'), 'QA08_detail.csv'); ev = put_df(Q8, 'qa08_summary.csv', sha(STORED / 'QA08_detail.csv'), 'computed from the table (rows evaluated per identity)')
q8n = int(Q8.rows_evaluated.sum()); q8v = int(Q8.n_violations.sum())
row('QA08', 'rows x identities with every term present', q8n, q8n - q8v, q8v, status_of(q8v), ev,
    'Scope: eight identities, of which only the first four are the registered ones; the identities that need n_cells_eligible or observed_nonzero cannot be checked because the table has no such columns. Rows with a NULL term are not evaluated. Rows evaluated per identity: ' + '; '.join(F(x) for x in Q8.rows_evaluated) +
    f' (sum {F(q8n)}); violations {q8v} (stored violation list: {int(pd.read_csv(STORED / "QA08_detail.csv").n_violations.sum())}). Method: recomputed from the seed-level table: (tr_, ev_, trpool_, evpool_) observed_eligible = observed_value + observed_missing; for tr_ and ev_: total = unavailable + structural_absence + observed_eligible and observed_value >= observed_zero.', C['run_date'], C['code_commit'])
# QA09
ev, _ = copy_stored('QA09', 'QA09_detail.csv'); d9 = pd.read_csv(STORED / 'QA09_detail.csv'); nf = int((~d9.monotone_ok.astype(bool)).sum())
row('QA09', REL.loc['QA09'].unit, len(d9), len(d9) - nf, nf, status_of(nf), ev, 'Method: reuse. Reads the seed-level table: ev_unavailable_rate (= ev_n_cells_unavailable / ev_n_cells_total) is non-increasing P1 >= P2 >= P3 >= P4 in every group (task, regime, window, split, subgroup, model, seed, pipeline), tolerance 1e-12.')
# QA10
put_file(stored('QA10', 'QA10_detail.csv'), 'QA10_detail.csv'); ev = put_df(Q10, 'qa10_summary.csv', sha(STORED / 'QA10_detail.csv'), 'computed from the table (groups and units)')
d10 = pd.read_csv(STORED / 'QA10_detail.csv'); d10a = d10[d10.is_ALL_slice.astype(bool)]; nf = int((~d10a.fixed_ok.astype(bool)).sum())
row('QA10', REL.loc['QA10'].unit, len(d10a), len(d10a) - nf, nf, status_of(nf), ev,
    f'Scope: the {F(len(d10a))} ALL/ALL groups = {int(units_in)} units x {len(d10a) // int(units_in)} groups (3 windows x 17 pipelines x 2 splits); all units are included (qa10_summary.csv). The SEEN/UNSEEN subgroup groups (14,688) are listed in the stored output; their support changes with the phase by design (the seen flag is computed at the cutoff of each phase) and they are not counted as violations. '
    'Method: reuse. Reads the seed-level table: c0/c1/c2_support of the evaluation set is equal across P1-P4 in every ALL/ALL group (task, window, split, model, seed, pipeline).', C['run_date'], C['code_commit'])
# QA11
ev, o11 = copy_stored('QA11', 'QA11_tensor_check.json'); bt = o11['by_task']
n11 = sum(t['cells_checked'] for t in bt); nf11 = sum(t['cells_nan'] + t['cells_not_equal_own_column_constant'] + t['mask_cells_not_0'] + t['flag_cells_not_0'] for t in bt)
row('QA11', REL.loc['QA11'].unit, n11, n11 - nf11, nf11, status_of(nf11), ev,
    f'Scope: the input tensors of the five pipelines without balancing (V0, V1, V5, V9, V13), windows W1-W3, test view, phases P1-P3, all rows, {o11["views_checked"]} views; the 12 pipelines with balancing are not read (they reuse the evaluation files of the parent imputer, inferred from the manifests). '
    f'Method: reuse. {F(n11)} cells of unavailable phases (' + ', '.join(f'{t["task"]} {F(t["cells_checked"])}' for t in bt) + '): ' + f'{sum(t["cells_not_equal_own_column_constant"] for t in bt)} cells different from the column constant, {sum(t["mask_cells_not_0"] for t in bt)} non-zero masks, {sum(t["flag_cells_not_0"] for t in bt)} non-zero phase flags.')
# QA14
ev, o14 = copy_stored('QA14', 'QA14_sanity.json')
row('QA14', REL.loc['QA14'].unit, o14['run_rows'], o14['run_rows'] - o14['violations_run'], o14['violations_run'], status_of(o14['violations_run']), ev,
    f'Scope: the shared feature tables of the hybrid scenario and the two views, not each unit or run file; the {o14["runs_bound"]} runs of CQ seed 42 (recurrent models) are bound to these inputs by manifest identifiers (data release id, input manifest sha256, split, phase, dictionary, label, layout sha256: {o14["runs_with_any_field_different"]} runs with a different field); the static layout of 11 columns and the control-regime inputs are not checked. '
    f'Method: reuse. Six input checks (prefix nesting, label identity, split identity, future perturbation, cutoff equality, cardinality): {o14["run_rows"]} rows, {o14["violations_run"]} violations, 100% of the sample; the checks do not use checkpoints, predictions or GPU.')
# QA17
ev_json, o17 = copy_stored('QA17', 'qa17_outcome.json')
ssum = {l.split(' *./')[1].strip(): l.split(' *./')[0] for l in open(RD / 'SHA256SUMS.txt', encoding='utf8') if ' *./' in l}
parts17 = []
for t_, rel_ in (('seed_level', 'QA17/qa17/qa17_seed_level.csv'), ('seed_agg', 'QA17/qa17/qa17_seed_agg.csv')):
    assert sha(RD / rel_) == ssum[rel_], rel_ + ': sha256 differs from the hash list of the data set'
    parts17.append(pd.read_csv(RD / rel_))
Q17 = pd.concat(parts17, ignore_index=True)
ev17 = put_df(Q17, 'qa17_columns.csv', ';'.join(ssum[r_] for r_ in ('QA17/qa17/qa17_seed_level.csv', 'QA17/qa17/qa17_seed_agg.csv')), 'the two per-column files of the stored output concatenated (table column kept); sha256 of each verified against the hash list of the data set')
n17 = len(Q17); p17 = int((Q17.status == 'PASS').sum()); nc17 = int((Q17.status == 'NOT_CHECKABLE').sum()); out17 = int((Q17.n_outside_domain.fillna(0) > 0).sum()); f17 = n17 - p17 - nc17 + out17
sc = o17['status_counts']
assert (n17, p17, nc17) == (o17['rows'], sum(v for k, v in sc.items() if k.endswith(':PASS')), sum(v for k, v in sc.items() if k.endswith('NOT_CHECKABLE'))), 'per-column files differ from the stored summary'
cost_ok = all(c_['status'] == 'PASS' for c_ in o17['cost_checks'])
st17 = 'PASS' if (nc17 == 0 and f17 == 0) else ('FAIL' if f17 > 0 else 'PARTIAL')
row('QA17', REL.loc['QA17'].unit, n17, p17, f17, st17, ev17,
    f'Scope: {F(n17)} column cases (seed-level 561 + seed-aggregated 1,797); {F(p17)} are checked and pass, {nc17} are NOT_CHECKABLE; pass + fail = {F(p17 + f17)} of {F(n17)}, so the row is PARTIAL. '
    'Method: reuse. Reads both tables and the unit dictionaries; the value-domain check (qa17_columns.csv): columns with a value outside the declared domain: ' + str(out17) + f'; the cost cross-checks (qa17_outcome.json): {sum(1 for c_ in o17["cost_checks"] if c_["status"] == "PASS")} of {len(o17["cost_checks"])} pass.')
assert cost_ok
# QA18
ev, _ = copy_stored('QA18', 'QA18_detail.csv'); d18 = pd.read_csv(STORED / 'QA18_detail.csv'); nr = d18[~d18.is_reason_column.astype(bool)]
tot18 = int(nr.n_null.sum()); ex_un = int(nr.n_null_without_reason_exact_key.sum()); wc_un = int(nr.n_null_without_reason_wildcard_aware.sum()); rc18 = int(d18[d18.is_reason_column.astype(bool)].n_null.sum())
row('QA18', REL.loc['QA18'].unit, tot18, tot18 - wc_un, wc_un, status_of(wc_un), ev,
    f'Method: reuse. Reads the seed-level table: every NULL cell outside the *_reason columns must have a key in the null_reason_map of its row (wildcard keys such as val_* or *_prev are supported with fnmatch). NULL cells outside the *_reason columns: {F(tot18)}; with an exact key: {F(tot18 - ex_un)}; matched by a wildcard key only: {F(ex_un)}; without a reason: {wc_un}. The NULL cells of the *_reason columns themselves ({F(rc18)}) are not counted.')
# QA20
ev, _ = copy_stored('QA20', 'QA20_detail.csv'); d20 = pd.read_csv(STORED / 'QA20_detail.csv'); nf = int((d20.dup_rows + d20.null_keys).sum())
row('QA20', REL.loc['QA20'].unit, int(d20.rows.sum()), int(d20.rows.sum()) - nf, nf, status_of(nf), ev, 'Method: reuse. Reads both tables: meta_obs_id is unique in the seed-level table (73,440 rows) and meta_obs_id_agg in the seed-aggregated table (24,480 rows), no duplicate and no null key; the count of the row is the sum of both tables.')
# QA19, QA24
put_file(stored('QA19', 'QA19_detail.csv'), 'QA19_detail.csv'); ev = put_df(Q19, 'qa19_summary.csv', sha(STORED / 'QA19_detail.csv'), 'computed from the table and the dictionary')
nr19 = int(Q19.loc[Q19.item == 'columns without a role', 'value'].iloc[0])
row('QA19', 'columns', len(SCHEMA), len(SCHEMA) - nr19, nr19, 'PASS' if nr19 == 0 and set(SCHEMA) == set(DIC.column_name) else 'FAIL', ev,
    f'Method: reuse of the check, summary computed from the table and the dictionary. Reads the seed-level table schema and the column dictionary: {len(SCHEMA)} columns in the table, {len(DIC)} in the dictionary, the two sets are {"equal" if set(SCHEMA) == set(DIC.column_name) else "different"}; every column has a role (' + ', '.join(f'{k} {v}' for k, v in sorted(roles.items())) + '); none has the role UNASSIGNED. QA19_detail.csv lists the columns without a role (empty).', C['run_date'], C['code_commit'])
put_file(stored('QA24', 'QA24_detail.csv'), 'QA24_detail.csv'); ev = put_df(Q24, 'qa24_summary.csv', sha(STORED / 'QA24_detail.csv'), 'computed from the table')
nv24 = int(Q24.n_runs_with_more_than_one_value.sum()); n24 = int(Q24.n_runs.iloc[0]) * len(Q24)
row('QA24', 'run x run-level column pairs', n24, n24 - nv24, nv24, status_of(nv24), ev,
    f'Method: reuse of the check, summary recomputed from the table. Reads the seed-level table: {len(Q24)} run-level columns (s_eff*, probe, time, energy, parameter counts, model tier, variant role) have one value within each of the {F(Q24.n_runs.iloc[0])} runs (run_id_after) over all phases, splits and subgroups; runs with more than one value: {nv24}. s_leak_probe_n_eval is not included because it differs between VALIDATION and TEST (split level). QA24_detail.csv lists the violations (empty).', C['run_date'], C['code_commit'])
# QA22
ev, o22 = copy_stored('QA22', 'qa22_summary.json')
prim = {k: v for k, v in o22['tasks'].items() if 'window_registry' in k}
n22 = sum(v['windows'] for v in prim.values()); f22 = sum(v['windows'] for v in prim.values() if not (v['passed_function_on_stored'] and v['passed_function_on_recomputed']))
row('QA22', REL.loc['QA22'].unit, n22, n22 - f22, f22, status_of(f22), ev,
    'Scope: the window-level split registries of CQ and LO, not the offering-level source table; the registry does not record a byte hash of the raw source. Method: reuse. The end-time order of the splits (tau_w <= min_evaluation_end) is evaluated two ways (stored flag; recomputed from the dates) for each task x window.')
r = REL.loc['QA16']
rows['QA16'] = ['QA16', r['name'], r.layer, r.unit, 0, 0, 0, 'NOT_RUN', '', '', '', '', 'Method: run on the final file set of the data record; the file names of the record are fixed at packaging, so the check is run then.']; DIFF_OK['QA16'] = False
if C.get('qa16_evidence'):   # QA16 outcome: read from the evidence table of qa16_record_integrity.py (every row compares an expected value with a recomputed one)
    q16 = pd.read_csv(C['qa16_evidence']); ev16 = put_file(C['qa16_evidence'], 'qa16_integrity.csv'); n16 = len(q16); f16 = int((~q16.match.astype(bool)).sum())
    row('QA16', 'files', n16, n16 - f16, f16, status_of(f16), ev16, 'Method: run on the final file set of the data record. sha256, row counts and entry lists are recomputed and compared with the values listed in the release folder (SHA256SUMS.txt and manifest), in the two part archives (SHA256SUMS.txt) and in PART_DERIVATION.json: ' + F(n16) + ' comparisons (qa16_integrity.csv): the release files, the hashes and row counts of the two tables, the entry list and the members of both part archives, and the four part tables (hash, rows, columns, rows of the task in the release table). Not hashed here: qa_outcomes.csv and the files that list its hash (PART_MANIFEST.json and SHA256SUMS.txt of each archive), because they hold this outcome; the archives are listed in SHA256SUMS_RECORD.txt. results.zip is outside the scope of this check.', C['qa16_run_date'], C.get('qa16_code_commit', ''))

# =============================== QA21 ====================================================
K = pd.read_csv(C['qa21'] + '/qa21_a_key_overlap_by_window.csv'); B = pd.read_csv(C['qa21'] + '/qa21_b_train_label_end_vs_tau.csv')
c1 = K[K.result.isin(['PASS', 'FAIL'])]; c2 = B[B.role == 'TRAIN']; info = K[K.result == 'INFO']
S3 = json.load(open(C['qa21'] + '/qa21_cond3_cond4_summary.json')); C5 = pd.read_csv(C['qa21'] + '/qa21_cond5_imputer_predictors_by_state.csv'); PR = pd.read_csv(C['qa21'] + '/qa21_cond5_predictors_by_state.csv'); PR['exemption'] = PR.exemption.fillna('').replace({'ruling 21': 'behavioural prefix base of CQ', 'ruling 67': 'per-phase coverage family'})   # neutral labels also for results stored with the earlier label
n3c = S3['n_runs_in_link_table']
conds = [(1, 'no key shared between partitions', bool((c1.result == 'PASS').all()), f'{len(c1)} intersections (enrollment_id, offering_id) over 6 task x window x 3 pairs: all {int(c1.n_overlap.sum())}. The same table shows overlaps on user_id ({F(info[info.key == "user_id"].n_overlap.sum())}) and course_id ({F(info[info.key == "course_id"].n_overlap.sum())}) summed over the 18 task x window x pair rows; they are marked INFO and are not part of the condition (different partitions of the same learners and courses)'),
         (2, 'no TRAIN label available after train_cutoff - embargo', bool((c2.result == 'PASS').all()), f'computed per enrollment row from the offering end date against tau_w minus the registered embargo ({int(c2.registered_embargo_gap_days.max())} days): TRAIN rows ending after the limit: {int(c2.n_labels_after_limit.sum())}, over {len(c2)} task x window'),
         (3, 'preprocessor fitted on TRAIN only', S3['cond3_pass'] == n3c, f"{S3['cond3_pass']}/{n3c} runs (via {len(pd.read_csv(C['qa21'] + '/qa21_s1_states_cond3_cond4.csv'))} S1 manifests)"),
         (4, 'no filling of future-unavailable cells', S3['cond4_pass'] == n3c, f"{S3['cond4_pass']}/{n3c} runs (future_imputed_cells = 0)"),
         (5, 'imputer_predictors contain no is_label_proxy = 1 feature', int((C5.n_proxy > 0).sum()) == 0, f'{int((C5.n_proxy == 0).sum())}/{len(C5)} S1 states with a multivariate imputer without a proxy name; predictor names by state with the flag of the dictionary of the run in qa21_cond5_predictors_by_state.csv ({F(len(PR))} names, {int(PR.is_label_proxy.sum())} flagged; {int((PR.exemption == "behavioural prefix base of CQ").sum())} names exempted as behavioural prefix bases of CQ and {int((PR.exemption == "per-phase coverage family").sum())} as per-phase coverage families)')]
TT = pd.DataFrame([dict(condition=c, definition=d, result='PASS' if ok else 'FAIL', evidence=e) for c, d, ok, e in conds]); TT.to_csv(E / 'qa21_conditions.csv', index=False)
for f in ['qa21_a_key_overlap_by_window', 'qa21_a_partition_unit_check', 'qa21_a_test_phase_consistency', 'qa21_b_train_label_end_vs_tau', 'qa21_s1_states_cond3_cond4', 'qa21_runs_cond3_cond4', 'qa21_cond5_imputer_predictors_by_state', 'qa21_cond5_predictors_by_state']:
    put_file(f"{C['qa21']}/{f}.csv", f'{f}.csv')
inp = pd.read_csv(C['qa21'] + '/qa21_inputs_sha256.csv'); inp['file'] = [f"{re.sub(r'[^A-Za-z0-9]+', '_', str(i)).strip('_')}.parquet" for i in inp.input]
put_df(inp[['input', 'file', 'sha256', 'n_rows']], 'qa21_inputs_sha256.csv', sha(C['qa21'] + '/qa21_inputs_sha256.csv'), 'file column replaced by a neutral identifier made from the input name')
npass = int((TT.result == 'PASS').sum()); r = REL.loc['QA21']
idx('qa21_conditions.csv', '', 'computed')
row('QA21', 'conditions of the guard', 5, npass, 5 - npass, 'PASS' if npass == 5 else 'FAIL', ('evidence/qa21_conditions.csv', sha(E / 'qa21_conditions.csv')),
    'Scope: the five registered conditions on the 36 units and 1,836 runs; condition 2 is computed per enrollment row from the offering end date, not per event; condition 5 on the 12 S1 states with a multivariate imputer; dictionary of the run: the eight behavioural prefix bases of CQ are exempted, and the per-phase coverage families are treated as behaviour observed up to the cutoff. ' + ' | '.join(f'C{c}: {e}' for c, _, _, e in conds) + '.', C['run_date'], C['code_commit'])

# =============================== QA23 ====================================================
S = pd.read_csv(C['qa23'] + '/qa23_summary_by_phase.csv'); U = pd.read_csv(C['qa23'] + '/qa23_unlisted_columns.csv'); R = pd.read_csv(C['qa23'] + '/qa23_review_table_check.csv')
R['ground_of_the_review'] = R.ground_of_the_review.map(neutral_ground)
put_file(C['qa23'] + '/qa23_audit_by_feature.csv', 'qa23_audit_by_feature.csv'); put_file(C['qa23'] + '/qa23_unlisted_columns.csv', 'qa23_unlisted_columns.csv')
put_df(R, 'qa23_review_table_check.csv', sha(C['qa23'] + '/qa23_review_table_check.csv'), 'ground label "review of <date>" replaced by "author review"')
inp = pd.read_csv(C['qa23'] + '/qa23_inputs_sha256.csv'); inp['file'] = [f"{re.sub(r'[^A-Za-z0-9]+', '_', str(i)).strip('_')}.parquet" for i in inp.input]
put_df(inp[['input', 'file', 'sha256']], 'qa23_inputs_sha256.csv', sha(C['qa23'] + '/qa23_inputs_sha256.csv'), 'file column replaced by a neutral identifier made from the input name')
rv = pd.read_csv(C['review_table']); rv['ground_of_the_review'] = rv.ground_of_the_review.map(neutral_ground)
put_df(rv, 'inputs_at_or_above_threshold_review.csv', sha(C['review_table']), 'ground label "review of <date>" replaced by "author review"')
put_file(C['qa23'] + '/qa23_summary_by_phase.csv', 'qa23_summary_by_phase.csv')
ok23 = int(S.qa23_ok.sum())
row('QA23', REL.loc['QA23'].unit, len(S), ok23, len(S) - ok23, 'PASS' if ok23 == len(S) else 'FAIL', ('evidence/qa23_summary_by_phase.csv', sha(E / 'qa23_summary_by_phase.csv')),
    f"Scope: the 24 task x window x phase cells on all TRAIN rows, with the dictionary of the run (the eight behavioural prefix bases of CQ exempted; the per-phase coverage families treated as behaviour observed up to the cutoff) and the review table (sha256 {sha(C['review_table'])[:16]}… of the review table; the copy in the evidence carries the label of the ground of each column; {len(R)} columns: " +
    ', '.join(f'{int(n)} by {g}' for g, n in R.groupby('ground_of_the_review').size().items()) + f'). Columns at or above the threshold: {int(S.n_needs_review.sum())} column-cells; columns at or above the threshold that are not in the review table: {len(U)}; table columns not at or above the threshold in this audit: {int((~R.flagged_in_this_audit).sum())}. Thresholds and scope as registered.',
    C['run_date'], C['code_commit'], name='audit of inputs associated with the label')

# =============================== QA07 and QA12: one per-file table =======================
KEY = ['unit', 'window_id', 'pipeline_id', 'eval_split', 'phase_id']
Q7C = ['qa07_n_nonfinite_prob', 'qa07_n_prob_out_of_0_1', 'qa07_n_sum_viol', 'qa07_n_bad_label', 'qa07_n_argmax_mismatch', 'qa07_n_pred_below_max']
def RN_of(df):   # files written before the column was renamed carry an earlier name of the same column
    return df.rename(columns={c: 'val_test_key_overlap' for c in df.columns if re.fullmatch(r'qa\d+p\d+_val_test_overlap', c)})
OLD = RN_of(pd.read_csv(C['old_read'])); OLD = OLD[OLD.group != 'mantis_v0'].copy(); OLD['unit'] = 'CQ_' + OLD.model + '_seed42'
NEW = pd.concat([RN_of(pd.read_csv(f)) for f in C['qa07_new']], ignore_index=True); NEW['unit'] = 'CQ_' + NEW.model + '_seed42'
M1 = OLD.merge(NEW[KEY + ['sha256'] + Q7C + ['qa07_max_abs_sum_err', 'qa07_n_ties']].rename(columns={c: c + '_n' for c in Q7C + ['qa07_max_abs_sum_err', 'qa07_n_ties', 'sha256']}), on=KEY, how='left')
assert M1.sha256_n.notna().all() and (M1.sha256 == M1.sha256_n).all(), 'the files read for QA07 are not the files read for QA12'
for c in Q7C + ['qa07_max_abs_sum_err', 'qa07_n_ties']:
    M1[c] = M1[c + '_n']
ca = [c for c in M1.columns if c.endswith('_sha256_available')][0]; ce = [c for c in M1.columns if c.startswith('sha256_equals_') and c != 'sha256_equals_reference'][0]
M1['reference_sha256_available'] = M1[ca]; M1['sha256_equals_reference'] = M1[ce]; A1 = M1
U_ = pd.concat([RN_of(pd.read_csv(f)) for f in sorted(glob.glob(C['units_dir'] + '/*_qa_files.csv'))], ignore_index=True)
U_ = U_[~U_.unit.isin(['CQ_RNN_seed42', 'CQ_LSTM_seed42', 'CQ_GRU_seed42', 'CQ_BILSTM_seed42']) & ~((U_.unit == 'CQ_MANTIS_V2_seed42') & (U_.window_id == 'W2'))]
EARL = pd.read_csv(C['earlier_files'])
M2 = U_.merge(EARL[KEY + ['sha256']].rename(columns={'sha256': 'reference_sha256'}), on=KEY, how='left')
M2['reference_sha256_available'] = M2.reference_sha256.notna(); M2['sha256_equals_reference'] = M2.sha256 == M2.reference_sha256
assert M2.duplicated(KEY).sum() == 0 and A1.duplicated(KEY).sum() == 0 and not (set(map(tuple, A1[KEY].values)) & set(map(tuple, M2[KEY].values)))
KEEP = KEY + ['bytes', 'sha256', 'n_rows', 'qa07_n_nonfinite_prob', 'qa07_n_prob_out_of_0_1', 'qa07_max_abs_sum_err', 'qa07_n_sum_viol', 'qa07_n_bad_label', 'qa07_n_argmax_mismatch', 'qa07_n_pred_below_max', 'qa07_n_ties',
              'qa12_split_col_ok', 'qa12_synthetic_like_columns', 'qa12_n_hash_null', 'qa12_n_hash_duplicate', 'qa12_pop_checked', 'qa12_n_not_in_population', 'qa12_pop_coverage', 'val_test_key_overlap', 'reference_sha256_available', 'sha256_equals_reference']
ALL = pd.concat([A1.assign(file_set='per-run files')[KEEP + ['file_set']], M2.assign(file_set='per-unit files')[KEEP + ['file_set']]], ignore_index=True)
ALL['qa07_file_ok'] = (ALL[Q7C] == 0).all(axis=1)
ALL['qa12_file_ok'] = ((ALL.qa12_n_not_in_population == 0) & (ALL.qa12_n_hash_null == 0) & (ALL.qa12_n_hash_duplicate == 0) & (ALL.qa12_split_col_ok == True) & ALL.qa12_synthetic_like_columns.isna() & (ALL.qa12_pop_checked.astype(str) == 'True'))
assert len(ALL) == 1836 * 8, len(ALL)
ef_all = put_df(ALL, 'qa07_qa12_prediction_files.csv', '', 'one row per prediction file (14,688); archive and folder names are not kept; sha256 of each file kept')
n_all = len(ALL); ok07, ok12 = int(ALL.qa07_file_ok.sum()), int(ALL.qa12_file_ok.sum())
n_runs_read = int(len(A1) // 8); n_other = len(M2)
eqv = int(ALL.sha256_equals_reference.sum()); hasv = int(ALL.reference_sha256_available.sum())
vt = ALL[ALL.val_test_key_overlap.notna()]
scope = (f'Scope: all {F(n_all)} prediction files of the 1,836 runs (8 each: VALIDATION and TEST, four phases), every file read: {F(len(A1))} files of {n_runs_read} runs (204 recurrent runs and 17 MantisV2 runs of CQ seed 42, window W2; file_set "per-run files") and {F(n_other)} files of the other {F(1836 - n_runs_read)} runs (36 units minus those runs; file_set "per-unit files"). '
         f'The sha256 of every file is in evidence/qa07_qa12_prediction_files.csv.')
row('QA07', 'prediction files', n_all, ok07, n_all - ok07, 'PASS' if ok07 == n_all else 'FAIL', ef_all, scope + ' Method: per file: columns present, no NaN or inf, probabilities in [0, 1], |sum of probabilities - 1| within 1e-4, y_true and y_pred valid labels, y_pred equal to the argmax, no y_pred below the maximum probability (ties counted separately); all criteria are computed from the file for every one of the files.', C['run_date'], C['code_commit'])
row('QA12', 'prediction files of the validation and test partitions', n_all, ok12, n_all - ok12, 'PASS' if ok12 == n_all else 'FAIL', ef_all,
    scope + f' Method: per file: eval_split equals the split of the file; no null or duplicate enrollment_id_hash; every hash is the salted hash of a real enrollment of the same window, split and phase (rows outside the population: {int(ALL.qa12_n_not_in_population.sum())}); no synthetic-like column name; VALIDATION and TEST keys of one run and phase disjoint ({int(vt.val_test_key_overlap.sum())} shared keys over {F(len(vt))} pairs).', C['run_date'], C['code_commit'])

# =============================== QA13 =====================================================
# Two evidence sets: (A) the stored evidence of the check for the runs written by their own runs (204 recurrent runs of CQ seed 42 and 17 MantisV2 runs of CQ seed 42, window W2);
# (B) qa13_checkpoints.py, which reads the stored checkpoint of every other run (one row per run, same checks).
SRC13 = Path(C['qa13_release_file']); assert sha(SRC13) == REL.loc['QA13'].evidence_sha256, 'QA13 evidence differs from the recorded value'
rec = pd.read_csv(SRC13); rec = rec[~rec.scope.astype(str).str.match(r'^(CQ|LO)_')].copy()   # the rows of the data-set runs; the other rows belong to control regimes
rec['scope'] = 'stored_checkpoint'; rec['pass'] = rec.verdict_final == 'OK'
mm = pd.read_csv(C['qa13_mantis']); mm['pass'] = mm.run_pass.astype(str) == 'True'
rd = rec.drop(columns=['pass']).copy()
rd['n_members_seen_before_predictions'] = rd.members_seen_before_predictions.map(lambda x: 0 if pd.isna(x) else len(str(x).split(';')))
rd = rd.drop(columns=['members_seen_before_predictions'])
for c_ in ('reference_source', 'best_epoch_reference'):   # text that names a table file is replaced by a neutral description of the reference
    rd[c_] = rd[c_].map(lambda x: 'stored table of the runs (best_epoch of the run manifest)' if isinstance(x, str) and re.search(r'\.csv', x) else x)
put_df(rd, 'qa13_recurrent_runs_detail.csv', sha(SRC13), f'{len(rec)} rows of the stored evidence file; scope label renamed; the list of archive member names replaced by its count; reference_source text neutral')
md = mm.drop(columns=['pass']).copy(); md['backbone_pin_sha256'] = [hashlib.sha256(x.encode()).hexdigest() for x in md.backbone_pin]; md = md.drop(columns=['backbone_pin'])
put_df(md, 'qa13_mantis_runs_detail.csv', sha(C['qa13_mantis']), 'stored evidence file of the 17 MantisV2 runs; the backbone pin text (model description, folder path, date) replaced by its sha256')
CK = pd.read_csv(C['qa13_checkpoint_runs']); CK['unit'] = CK.task + '_' + CK.model_name + '_seed' + CK.seed.astype(str)
CK['backbone_pin_sha256'] = [hashlib.sha256(x.encode()).hexdigest() if isinstance(x, str) else None for x in CK.backbone_pin]; CK = CK.drop(columns=['backbone_pin'])   # the pin text is replaced by its sha256
mmk = CK.family == 'mantis_probe'
dig = CK[mmk].groupby('unit')[['spec_digest', 'encoder_digest', 'backbone_pin_sha256']].nunique()
mm['backbone_pin_sha256'] = [hashlib.sha256(x.encode()).hexdigest() for x in mm.backbone_pin]
cq42 = pd.concat([CK[mmk & (CK.unit == 'CQ_MANTIS_V2_seed42')][['spec_digest', 'encoder_digest', 'backbone_pin_sha256']], mm[['spec_digest', 'encoder_digest', 'backbone_pin_sha256']]])
same_prep = {u: bool((dig.loc[u] == 1).all()) for u in dig.index}; same_prep['CQ_MANTIS_V2_seed42'] = bool((cq42.nunique() == 1).all())
CK['C6_same_preprocessing_in_unit'] = [same_prep.get(u) if m_ else None for u, m_ in zip(CK.unit, mmk)]
chk_cols = [c for c in CK.columns if re.match(r'^C\d', c) and c != 'C6_same_preprocessing_in_unit'] + ['model_revision_equal', 'adapter_digest_equal', 'epochs_equal']
CK['pass'] = (CK.verdict == 'OK') & CK.C6_same_preprocessing_in_unit.fillna(True).astype(bool)
for c in ['C1_sha_equals_recorded', 'C2_layout_in_checkpoint_equals_file', 'C3_best_epoch_equals_history_rule', 'C4_best_epoch_equals_manifest', 'C7_layout_sha_equals_manifest']:   # recurrent and PatchTST rows: every named check true
    assert CK.loc[~mmk, c].astype(str).eq('True').all(), c
for c in ['C1_sha_equals_recorded', 'C3_best_epoch_equals_record', 'model_revision_equal', 'adapter_digest_equal', 'epochs_equal']:   # MantisV2 rows
    assert CK.loc[mmk, c].astype(str).eq('True').all(), c
put_df(CK, 'qa13_checkpoint_runs.csv', sha(C['qa13_checkpoint_runs']), 'one row per run read with qa13_checkpoints.py; unit identifier and the preprocessing comparison within the unit added; the backbone pin text replaced by its sha256')
HK = {'sha256_tar_stream': 'sha256_of_file_read_from_run_file', 'sha256_drive_listing': 'sha256_from_file_listing'}
COV = pd.read_csv(C['qa13_coverage']); COV['unit'] = COV.task + '_' + COV.model + '_seed' + COV.seed.astype(str)
COV['hash_kind'] = COV.hash_kind.map(HK).fillna(COV.hash_kind); COV['checkpoint_name'] = COV.checkpoint_name.astype(str).map(base)
COV['checkpoint_kind'] = COV.checkpoint_name.map(lambda x: 'model.pt' if x == 'model.pt' else 'probe_head.pt' if x == 'probe_head.pt' else 'other')
put_df(COV[['unit', 'window', 'pipeline', 'n_checkpoint_files', 'checkpoint_kind', 'hash_kind', 'hash_value', 'ambiguity', 's1_preprocessor_sha256', 'n_manifests_for_run']], 'qa13_recorded_hashes_by_run.csv', sha(C['qa13_coverage']),
       'recorded sha256 of the checkpoint of every run (earlier per-run table); archive, package and source columns removed; checkpoint_name reduced to checkpoint_kind; hash_kind renamed')
KIND = pd.concat([pd.DataFrame(dict(unit='CQ_' + rec.model_name + '_seed42', window_id=rec.window_id, pipeline_id=rec.pipeline_id, kind='recurrent', checkpoint_sha256=rec.model_pt_sha256, **{'pass': rec['pass']})),
                  pd.DataFrame(dict(unit='CQ_MANTIS_V2_seed42', window_id='W2', pipeline_id=mm.pipeline, kind='mantis', checkpoint_sha256=mm.checkpoint_sha256, **{'pass': mm['pass']}))], ignore_index=True)
ALL13 = pd.concat([KIND, CK.assign(kind=np.where(mmk, 'mantis', 'recurrent_or_patchtst'))[['unit', 'window_id', 'pipeline_id', 'kind', 'checkpoint_sha256', 'pass']]], ignore_index=True)
assert ALL13.duplicated(['unit', 'window_id', 'pipeline_id']).sum() == 0
REC = COV[['unit', 'window', 'pipeline', 'hash_value', 'hash_kind']].rename(columns={'window': 'window_id', 'pipeline': 'pipeline_id', 'hash_value': 'recorded_sha256', 'hash_kind': 'recorded_hash_kind'})
ALL13 = ALL13.merge(REC, on=['unit', 'window_id', 'pipeline_id'], how='left'); assert ALL13.recorded_sha256.notna().all() and len(ALL13) == 1836
ALL13['sha256_equals_recorded'] = ALL13.checkpoint_sha256 == ALL13.recorded_sha256
ALL13['pass_basis'] = np.where(ALL13.kind == 'recurrent', 'stored verdict_final of the check (does not test the recorded hash)', np.where((ALL13.unit == 'CQ_MANTIS_V2_seed42') & ALL13.index.isin(range(len(KIND))), 'stored run_pass of the check (does not test the recorded hash)', 'checks on the checkpoint read here (including the recorded hash)'))
put_df(ALL13, 'qa13_runs.csv', sha(SRC13), f'{len(KIND)} runs of the stored evidence ({len(rec)} recurrent runs of CQ seed 42 and {len(mm)} MantisV2 runs of CQ seed 42, window W2) and {len(CK)} runs read with qa13_checkpoints.py; one table with pass per run')
n13 = len(ALL13); p13 = int(ALL13['pass'].sum()); fam = CK.family.value_counts(); mpr = CK[mmk]
withp = int(mpr.saved_probabilities_argmax_equals_predictions.notna().sum()); okp = int(mpr.saved_probabilities_argmax_equals_predictions.astype(str).eq('True').sum()); nop = int(len(mpr) - withp)
st13 = 'PASS' if (n13 == 1836 and p13 == n13) else ('FAIL' if n13 == 1836 else 'PARTIAL')
eqr = int(ALL13.sha256_equals_recorded.sum()); dif = ALL13[~ALL13.sha256_equals_recorded]
dif_rec = int((dif.kind == 'recurrent').sum()); dif_w2 = sorted(dif[(dif.kind == 'mantis')].pipeline_id.tolist(), key=lambda x: int(x[1:])); eq_w2 = sorted(ALL13[(ALL13.sha256_equals_recorded) & (ALL13.index < len(KIND)) & (ALL13.kind == 'mantis')].pipeline_id.tolist(), key=lambda x: int(x[1:]))
w2_arg = int(mm.saved_probabilities_argmax_equals_predictions.astype(str).eq('True').sum())
assert (dif.recorded_hash_kind == 'sha256_from_file_listing').all() and not (CK.checkpoint_sha256 != CK.recorded_sha256).any()
row('QA13', 'runs', n13, p13, n13 - p13, st13, ('evidence/qa13_runs.csv', sha(E / 'qa13_runs.csv')),
    f'Scope: all {F(n13)} runs are checked on the stored checkpoints, in two kinds of evidence. Checkpoint sha256 equal to the recorded sha256: {F(eqr)} runs (all {F(len(CK))} runs read here and {len(eq_w2)} of the {len(mm)} MantisV2 W2 runs: {", ".join(eq_w2)}). Recorded sha256 refers to another file: {len(dif)} runs ({dif_rec} recurrent runs of CQ seed 42 and {len(dif_w2)} MantisV2 W2 runs: {", ".join(dif_w2)}). '
    f'Basis of the pass: {F(len(KIND))} runs by the stored verdict ({len(rec)} recurrent runs of CQ seed 42, verdict_final, and {len(mm)} MantisV2 runs of CQ seed 42, window W2, run_pass), which does not test the recorded hash; {F(len(CK))} runs read with qa13_checkpoints.py ({F(fam.get("checkpoint", 0))} recurrent or PatchTST runs and {F(fam.get("mantis_probe", 0))} MantisV2 runs, {CK.unit.nunique()} units). '
    f'For the {len(dif)} runs whose recorded hash refers to another file, the recorded hash is the hash of the loose file listed for the same cell in a listing of the files of the cell (hash kind sha256_from_file_listing), while the checkpoint checked here is the one stored with the run of the data set; the two files were not compared. Columns recorded_sha256 and sha256_equals_recorded of qa13_runs.csv and qa13_recorded_hashes_by_run.csv give the values. '
    f'Limits: a checkpoint does not prove that the predictions were produced from it; the statement "one checkpoint for all four phases" rests on the code of the runner, and it can be tested on the predictions only for MantisV2 runs with stored probabilities ({w2_arg}/{len(mm)} MantisV2 W2 runs and {okp}/{withp} other MantisV2 runs: saved probabilities give the stored predictions by argmax, {w2_arg + okp}/{len(mm) + withp} in all; {nop} MantisV2 runs have no stored probability files, so that comparison is not part of their check). '
    'The adapter digest is taken from the field of the cell record and is not recomputed from the adapter file; the recorded values of the per-run table are file-listing hashes of the cells. '
    'Method for the runs read here: sha256 of the checkpoint is compared with the recorded value; the preprocessing embedded in the checkpoint equals the stored layout of the run and its sha256 equals the one in the manifest; best_epoch in the checkpoint equals the epoch chosen from the training history by the rule of the runner and the value recorded in the manifest (recurrent and PatchTST); for MantisV2 best_epoch equals the cell record, model revision, adapter digest and epoch counts equal the record and the manifest, and the spec digest, encoder digest and backbone pin are the same for all runs of a unit.', C['run_date'], C['code_commit'])

# =============================== QA17: breakdown of the cases that cannot be checked =============
def all_null_columns(path):
    pf = pq.ParquetFile(path); n = pf.metadata.num_rows; out = []
    for name in pf.schema.names:
        col = pq.read_table(path, columns=[name]).column(0)
        if col.null_count == n: out.append(name)
    return out


def category(c):
    if c.endswith('_reason'): return '*_reason text column'
    if c.startswith('run_id_ref'): return 'run_id_ref (provenance)'
    if c.startswith('acctempo_m3_ref') or c.startswith('acctempo_m3_delta_ref'): return 'acctempo_m3_ref / acctempo_m3_delta_ref (TARGET role, declared domain, no values)'
    return 'other'


nl = [('seed_level', c) for c in all_null_columns(SEED_LEVEL)] + [('seed_agg', c) for c in all_null_columns(SEED_AGG)]
Q17B = pd.DataFrame([dict(table=t, column=c, category=category(c)) for t, c in nl])
put_df(Q17B, 'qa17_not_checkable_columns.csv', '', 'computed from the two tables: columns that are entirely NULL, with the category of the column')
rq = rows['QA17']; cat_n = Q17B.groupby('category').size().to_dict(); nd = Q17B.column.nunique()
assert len(Q17B) == nc17 == 76 and 'other' not in cat_n, cat_n
assert set(zip(Q17B.table, Q17B.column)) == set(zip(Q17[Q17.status == 'NOT_CHECKABLE'].table, Q17[Q17.status == 'NOT_CHECKABLE'].column_name)), 'the entirely NULL columns of the tables differ from the NOT_CHECKABLE columns of the stored per-column files'
rq[12] = rq[12].replace('are NOT_CHECKABLE;', f'are NOT_CHECKABLE (columns that are entirely NULL, recomputed from the tables, qa17_not_checkable_columns.csv: {len(Q17B)} cases in {nd} distinct columns: ' + ', '.join(f'{v} {k.split(" (")[0]}' for k, v in sorted(cat_n.items())) + '; the registered rule does not count an entirely NULL column as pass);')
rows['QA17'] = rq

for c_ in ['QA01', 'QA05', 'QA09', 'QA11', 'QA14', 'QA15', 'QA17', 'QA18', 'QA20', 'QA22']:   # rows whose counts are read from the stored output must equal the row of the table recorded before
    assert DIFF_OK[c_], (c_, 'counts differ from the table recorded before')

# =============================== differences from the table recorded before =================
REASON = {'QA03': 'the stored row counts the full grid (71 metrics x 73,440 rows); the package counts the evaluable cells (after, before and delta all non-NULL)',
          'QA04': 'the stored row counts the full grid (15 metrics x 73,440 rows); the package counts the evaluable cells (delta, delta_imp and delta_bal all non-NULL)',
          'QA07': 'the stored row covers 1,768 prediction files of the runs written by their own runs; the package reads all 14,688 files',
          'QA08': 'the stored row counts 8 identities x 73,440 rows; the package counts the rows with every term present per identity',
          'QA12': 'the stored row is a manifest-level check of 204 inputs with status PARTIAL; the package reads all 14,688 prediction files',
          'QA13': 'same checks and status; the stored row counts the 221 runs checked then, the package covers all 1,836 runs (checkpoints of the other 1,615 runs read)',
          'QA16': 'the stored row is PASS on the file set recorded for it; the package runs the check on the final file set of the data record',
          'QA21': 'the stored row is NOT_RUN; the package runs the five conditions', 'QA23': 'the stored row is NOT_RUN; the package runs the audit'}
dr = []
for cid in REL.index:
    p = rows[cid]; r = REL.loc[cid]
    if not DIFF_OK.get(cid, False):
        dr.append(dict(check_id=cid, table_n=int(r.n_units_checked), table_pass=int(r.n_pass), table_fail=int(r.n_fail), table_status=r.status, package_n=p[4], package_pass=p[5], package_fail=p[6], package_status=p[7], reason=REASON.get(cid, 'see note of the row')))
DF = pd.DataFrame(dr); put_df(DF, 'differences_from_release_table.csv', '', 'computed: rows whose counts or status differ from the table of the data set recorded before')

# =============================== finish ===================================================
out = pd.DataFrame([rows[f'QA{i:02d}'] for i in range(1, 25)], columns=COLS)
PN = pd.read_csv(Path(__file__).with_name('public_names.csv')).set_index('check_id')   # printed names and units (English)
out['name'] = out.check_id.map(PN.name); out['unit'] = out.check_id.map(PN.unit)
assert out.name.notna().all() and out.unit.notna().all()
out.to_csv(O / 'qa_outcomes.csv', index=False)
INDEX = [x for x in INDEX if (E / x['file'].split('/', 1)[1]).exists()]
IDX = pd.DataFrame(INDEX).drop_duplicates('file', keep='last'); IDX['sha256'] = [sha(O / f) for f in IDX.file]
IDX.to_csv(E / 'EVIDENCE_INDEX.csv', index=False)
print(out[['check_id', 'n_units_checked', 'n_pass', 'n_fail', 'status']].to_string()); print(DF[['check_id']].T.to_string())
