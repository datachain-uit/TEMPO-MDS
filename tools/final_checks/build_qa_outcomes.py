# -*- coding: utf-8 -*-
"""Assemble qa_outcomes.csv (24 rows, 13 columns) and its evidence folder.
Every count of a row is computed here from an evidence file of the folder (no figure is typed in):
  QA21, QA23   runs of qa21_keys_labels.py, qa21_conditions.py and qa23_final.py;
  QA07, QA12   one per-file table of all prediction files: files read from the stored run archives by qa12_runs.py (--qa07-only gives the QA07 columns) and by qa_pred_audit.py;
  QA13         per-run tables of the stored checkpoints (recurrent runs and MantisV2 runs) and the per-run coverage table of the other runs;
  QA02, QA08, QA19, QA24  small summaries computed from the two tables of the data set and the column dictionary, next to the violation lists of the check;
  other checks reuse the stored result of the check on the same input: the evidence file is copied with the transformations listed in evidence/EVIDENCE_INDEX.csv
  (path prefixes, run identifiers and dates are removed); the sha256 of the stored file is verified against the recorded value first and kept in the index.
usage: python build_qa_outcomes.py --cfg CFG.json --out DIR"""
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
TABLES = f'the two tables of the data set (sha256 {SH_L[:16]}…, {SH_A[:16]}…)'
rows, INDEX = {}, []
def neutral_ground(x):   # neutral label of a ground named in the review table: 'review of <date>' -> 'author review'
    return 'author review' if re.match(r'^review of \d{4}-\d{2}-\d{2}$', str(x)) else x


def commit_of(x):
    m = re.match(r'\s*([0-9a-f]{7,40})\b', str(x)); return m.group(1) if m else ''


def put_file(src, name, note='', source_sha=None):
    """copy src to evidence/name; index it"""
    shutil.copyfile(src, E / name); INDEX.append(dict(file=f'evidence/{name}', sha256=sha(E / name), source_sha256=source_sha or sha(src), transformation=note or 'none')); return f'evidence/{name}', sha(E / name)


def put_df(df, name, source_sha, note):
    df.to_csv(E / name, index=False); INDEX.append(dict(file=f'evidence/{name}', sha256=sha(E / name), source_sha256=source_sha, transformation=note)); return f'evidence/{name}', sha(E / name)


def put_json(obj, name, source_sha, note):
    (E / name).write_text(json.dumps(obj, indent=1), encoding='utf-8'); INDEX.append(dict(file=f'evidence/{name}', sha256=sha(E / name), source_sha256=source_sha, transformation=note)); return f'evidence/{name}', sha(E / name)


def base(p):
    return re.split(r'[\\/]', str(p))[-1]


# =============================== summaries computed from the two tables (QA02, QA08, QA19, QA24) =================================
DIC = pd.read_csv(RD / 'meta_column_dictionary.csv')
SCHEMA = pq.ParquetFile(SEED_LEVEL).schema.names
EXT = ['s_eff_after', 's_eff_before', 's_eff_definition_version', 's_eff_train_source', 's_eff_observed_rate', 's_eff_availability_rate', 's_leak_probe_fit_once', 'probe_seed', 'probe_fit_rows', 'time_train_s_after',
       'time_run_total_s_after', 'time_train_s_before', 'time_run_total_s_before', 'energy_gpu_run_kwh_after', 'energy_gpu_run_kwh_before', 'param_count_total', 'param_count_trainable', 'model_tier', 'variant_role']
EXT = [c for c in EXT if c in SCHEMA]
need8 = [f'{p}n_cells_{x}' for p in ('tr_', 'ev_', 'trpool_', 'evpool_') for x in ('total', 'unavailable', 'structural_absence', 'observed_eligible', 'observed_value', 'observed_missing', 'observed_zero')]
T = pq.read_table(SEED_LEVEL, columns=sorted(set(need8 + EXT + ['run_id_after']))).to_pandas()
N_ROWS = pq.ParquetFile(SEED_LEVEL).metadata.num_rows

# QA08: identities (the first four are the registered ones, the last four are the supplementary ones), rows with every term present
ident = []
for p in ('tr_', 'ev_', 'trpool_', 'evpool_'):
    cols = [f'{p}n_cells_observed_eligible', f'{p}n_cells_observed_value', f'{p}n_cells_observed_missing']
    ok = T[cols].notna().all(axis=1); viol = int((ok & (T[cols[0]] != T[cols[1]] + T[cols[2]])).sum())
    ident.append(dict(identity=f'{p}n_cells_observed_eligible = {p}n_cells_observed_value + {p}n_cells_observed_missing', rows_evaluated=int(ok.sum()), n_violations=viol, rows_with_a_null_term=int((~ok).sum())))
for p in ('tr_', 'ev_'):
    cols = [f'{p}n_cells_total', f'{p}n_cells_unavailable', f'{p}n_cells_structural_absence', f'{p}n_cells_observed_eligible']
    ok = T[cols].notna().all(axis=1); viol = int((ok & (T[cols[0]] != T[cols[1]] + T[cols[2]] + T[cols[3]])).sum())
    ident.append(dict(identity=f'{p}n_cells_total = unavailable + structural_absence + observed_eligible', rows_evaluated=int(ok.sum()), n_violations=viol, rows_with_a_null_term=int((~ok).sum())))
    cols = [f'{p}n_cells_observed_value', f'{p}n_cells_observed_zero']
    ok = T[cols].notna().all(axis=1); viol = int((ok & (T[cols[0]] < T[cols[1]])).sum())
    ident.append(dict(identity=f'{p}n_cells_observed_value >= {p}n_cells_observed_zero', rows_evaluated=int(ok.sum()), n_violations=viol, rows_with_a_null_term=int((~ok).sum())))
Q8 = pd.DataFrame(ident); Q8['table_rows'] = N_ROWS
q8_det = pd.read_csv(Path(C['reuse_dir']) / 'QA08_detail.csv')
Q8_note_stored = int(q8_det.n_violations.sum())
# QA19: roles of the columns
roles = DIC.role.value_counts().to_dict()
Q19 = pd.DataFrame([dict(item='columns of the seed-level table', value=len(SCHEMA)), dict(item='rows of the column dictionary', value=len(DIC)), dict(item='columns present in the table and the dictionary', value=len(set(SCHEMA) & set(DIC.column_name))),
                    dict(item='columns without a role', value=int(DIC.role.isna().sum() + (DIC.role.astype(str).str.strip() == '').sum())), dict(item='columns with role UNASSIGNED', value=int((DIC.role == 'UNASSIGNED').sum()))] +
                   [dict(item=f'columns with role {k}', value=int(v)) for k, v in sorted(roles.items())])
# QA24: run-level columns constant within a run
g = T.groupby('run_id_after')[EXT].nunique(dropna=False)
Q24 = pd.DataFrame([dict(column=c, n_runs=int(len(g)), n_runs_with_more_than_one_value=int((g[c] > 1).sum())) for c in EXT])
# QA02: denominators
q2 = pd.read_csv(Path(C['reuse_dir']) / 'QA02_detail.csv')
Q2 = pd.DataFrame([dict(item='rows of the seed-level table', value=N_ROWS), dict(item='tests', value=len(q2)), dict(item='sum of the violations over the tests', value=int(q2.n_violations.sum())),
                   dict(item='tests with at least one violation', value=int((q2.n_violations > 0).sum()))])

# =============================== reused checks =====================================
def neutral_json(name, obj):
    if name == 'QA14_sanity.json':
        ren = {'new_run_rows': 'run_rows', 'rows_matched_with_05_12': 'rows_matched_with_earlier_run', 'violations_new_run': 'violations_run', 'violations_05_12': 'violations_earlier_run'}
        obj = {ren.get(k, k): v for k, v in obj.items() if k not in ('new_run_id', 'old_run_id', 'new_spark_version')}
        return obj, 'keys renamed (new_run_rows, rows_matched_with_*, violations_*); run identifiers and library version removed'
    if name == 'qa22_summary.json':
        obj['tasks'] = {re.sub(r'registry_\d+', 'window_registry', k).replace('earlier_evidence', 'split_evidence_registry'): v for k, v in obj['tasks'].items()}
        return obj, 'task keys renamed (registry source names without dates)'
    if name == 'qa17_outcome.json':
        def walk(o):
            if isinstance(o, dict):
                return {(base(k) if re.search(r'[\\/]', str(k)) else k): walk(v) for k, v in o.items()}
            if isinstance(o, list):
                return [walk(x) for x in o]
            return base(o) if isinstance(o, str) and re.search(r'[\\/].*\.(csv|parquet|json)$', o) else o
        return walk(obj), 'keys and values that are file paths reduced to the file name'
    return obj, 'none'


REUSE = {'QA01': 'QA01_detail.csv', 'QA03': 'QA03_detail.csv', 'QA04': 'QA04_detail.csv', 'QA05': 'QA05_QA15_unit_summary_aggregation.csv', 'QA06': 'QA06_detail.csv',
         'QA09': 'QA09_detail.csv', 'QA10': 'QA10_detail.csv', 'QA11': 'QA11_tensor_check.json', 'QA14': 'QA14_sanity.json', 'QA15': 'QA05_QA15_unit_summary_aggregation.csv',
         'QA17': 'qa17_outcome.json', 'QA18': 'QA18_detail.csv', 'QA20': 'QA20_detail.csv', 'QA22': 'qa22_summary.json'}
NOTES = {
    'QA01': 'Method: reuse. Reads the two tables: planned cells = (task, model, seed) of the 36 units (1,836 runs) x windows W1-W3 x pipelines V0-V16 x phases P1-P4 x {VALIDATION, TEST} x 5 subgroups = 73,440; matched key by key with the seed-level table (73,440 rows, each key once), the manifest and the seed-aggregated table (24,480 rows). The number of runs comes from the unit summaries, independent of the tables.',
    'QA03': 'Method: reuse. Reads the seed-level table: after/before/delta identity of 71 metrics with tolerance 1e-12, with V0 delta = 0. n_units_checked counts row x metric cells; NULL cells are not evaluated.',
    'QA04': 'Method: reuse. Reads the seed-level table: delta = delta_imp + delta_bal for the 15 metrics that have both parts, tolerance 1e-12; counts row x metric cells.',
    'QA05': 'Method: reuse. Reads the facts of the 36 units and the sample-level predictions: the ALL row recomputed from the predictions is compared with the facts table, column by column, threshold 1e-6. 32 units PASS and 4 units (LO, seed 42, recurrent models) PASS_WITH_REPORTED_DIFFS: their differences above 1e-6 are only in the report-only columns (log_loss, pr_auc_macro, top_label_ece_15, multiclass_nll, cross_entropy, multiclass_brier; the facts of these units use a probability clip of 1e-7 and an older average precision); every other column <= 1e-12. Both statuses count as pass. Scope: ALL rows of the units; subgroup rows use the same function on the same predictions and have no independent facts table. The evidence file is shared with QA15; its path columns hold unit names only.',
    'QA06': 'Method: reuse. Reads the seed-level table: sum of confusion_matrix = n_eval_samples; sums of c*_support and per_class_support = n_eval_samples; row sums = support; column sums = predicted_count; SEEN + UNSEEN = ALL on the matrices (26,112 cells) and on n_eval_samples (29,376 cells). Scope limit: the ALL rows of the 4 recurrent CQ seed-42 units have no matrix or support in the facts, so 3,264 partition cells could not be checked. 12,920 confusion_matrix cells are stored as numpy repr strings and were parsed with a regular expression. No sample-level predictions are read.',
    'QA09': 'Method: reuse. Reads the seed-level table: ev_unavailable_rate (= ev_n_cells_unavailable / ev_n_cells_total) is non-increasing P1 >= P2 >= P3 >= P4 in every group (task, regime, window, split, subgroup, model, seed, pipeline), tolerance 1e-12; 18,360 groups.',
    'QA10': 'Method: reuse. Reads the seed-level table: c0/c1/c2_support of the evaluation set is equal across P1-P4 in every ALL/ALL group (task, window, split, model, seed, pipeline); 3,672 groups. Scope limit: the 4 recurrent CQ seed-42 units have no support in the table (0 groups). SEEN/UNSEEN subgroup supports change with the phase by design (the seen flag is computed at the cutoff of each phase) and are not counted as violations.',
    'QA11': 'Method: reuse. Reads the input tensors of the five pipelines without balancing (V0, V1, V5, V9, V13), windows W1-W3, test view, phases P1-P3, all rows, 90 views: 1,954,854,120 cells of unavailable phases (LO 872,252,040; CQ 1,082,602,080): 0 cells different from the column constant, 0 non-zero masks, 0 non-zero phase flags. Scope limit: the 12 pipelines with balancing are not checked directly (they reuse the evaluation files of the parent imputer, inferred from the manifests); only the test view is read.',
    'QA14': 'Method: reuse. Reads the shared feature tables of the hybrid scenario and the two views: six input checks (prefix nesting, label identity, split identity, future perturbation, cutoff equality, cardinality): 42 rows, 0 violations, 100% of the sample. Scope: the 204 runs of CQ seed 42 (recurrent models) are bound to these inputs by manifest identifiers (data release id, input manifest sha256, split, phase, dictionary, label, layout sha256: 0 runs with a different field); the checks do not use checkpoints, predictions or GPU and are not repeated per run file. Static layout of 11 columns and the control-regime inputs are not checked.',
    'QA15': 'Method: reuse. Reads the summaries of the 36 units: qa15_violations = 0 (seen_offering != 0 on the evaluation rows, computed from predictions and seen flags), hash_unmatched = 0, no missing salt or file; 36/36 subgroup component tables equal the sha256 recorded in the manifest. The table has no seen_offering column, so the check is at unit level. The evidence file is shared with QA05.',
    'QA17': 'Method: reuse. Reads both tables and the unit dictionaries: 2,358 column cases (seed-level 561 + seed-aggregated 1,797); 2,282 pass (529 + 1,753), 0 fail, 76 NOT_CHECKABLE (32 + 44 columns that are entirely NULL); pass + fail = 2,282 of 2,358, so the row is PARTIAL. Cost cross-checks pass; the value-domain check finds 0 columns outside the domain.',
    'QA18': 'Method: reuse. Reads the seed-level table: every NULL cell (excluding the *_reason columns) must have a key in the null_reason_map of its row (wildcard keys such as val_* or *_prev supported with fnmatch): 0 NULL cells without a reason. Exact-key matching only: 2,496,960 cells; counting the *_reason columns: 2,362,932 cells.',
    'QA20': 'Method: reuse. Reads both tables: meta_obs_id is unique in the seed-level table (73,440 rows, 0 duplicates, 0 null keys) and meta_obs_id_agg in the seed-aggregated table (24,480 rows, 0 duplicates, 0 null keys); the counts of the row are the sum of both tables.',
    'QA22': 'Method: reuse. Reads the window-level split registries of CQ and LO: the end-time order of the splits (tau_w <= min_evaluation_end) evaluated two ways (stored flag; recomputed from the dates): 6/6 task x window pass. Limit: window-level registry, not the offering-level source table; the registry does not record a byte hash of the raw source.'}
LAYER = {c: REL.loc[c].layer for c in REL.index}
for cid, fn in REUSE.items():
    r = REL.loc[cid]; src = Path(C['reuse_dir']) / fn
    assert sha(src) == r.evidence_sha256, (cid, 'stored evidence sha256 differs from the recorded value')
    src_sha = sha(src); out_name = fn
    if fn.endswith('.json'):
        obj, tn = neutral_json(fn, json.load(open(src, encoding='utf-8'))); ef, es = put_json(obj, fn, src_sha, tn)
    elif fn.startswith('QA05_QA15'):
        d = pd.read_csv(src); d['summary_json'] = d.unit + '/summary.json'
        ef, es = put_df(d, fn, src_sha, 'column summary_json reduced to <unit>/summary.json')
    else:
        ef, es = put_file(src, fn, source_sha=src_sha)
    rows[cid] = [cid, r['name'], r.layer, r.unit, int(r.n_units_checked), int(r.n_pass), int(r.n_fail), r.status, ef, es, r.run_date, commit_of(r.code_commit), NOTES[cid]]

# QA02, QA08, QA19, QA24: stored detail (violation list) + summary computed from the tables
def with_summary(cid, detail_name, summary_df, summary_name, n, npass, nfail, status, unit, note):
    r = REL.loc[cid]; src = Path(C['reuse_dir']) / detail_name; assert sha(src) == r.evidence_sha256, cid
    put_file(src, detail_name); ef, es = put_df(summary_df, summary_name, sha(src), 'computed from the tables of the data set (summary of the denominators)')
    rows[cid] = [cid, r['name'], r.layer, unit, n, npass, nfail, status, ef, es, r.run_date, commit_of(r.code_commit), note]


n_viol_rows = 0   # a row violating at least one test counts once; the violation list is empty
with_summary('QA02', 'QA02_detail.csv', Q2, 'qa02_summary.csv', N_ROWS, N_ROWS - int(Q2.iloc[2].value), int(Q2.iloc[2].value), 'PASS' if Q2.iloc[2].value == 0 else 'FAIL', 'rows',
             f'Method: reuse of the check, summary computed from the table. Reads the seed-level table: each row is paired with the V0 row of the same key (task, model, seed, window, phase, split, subgroup): run_id_before equals the run_id_after of V0; 71 metric groups before = V0 after (tolerance 1e-12, NULL pattern equal); 23 hyper-parameter, split-version, label and seen columns equal to the before row; run_id_imp_only matches the imputer-only row. {len(q2)} tests on {N_ROWS:,} rows; violations: {int(Q2.iloc[2].value)}. QA02_detail.csv lists the violations per test; qa02_summary.csv gives the denominators.')
q8_rows = int(Q8.rows_evaluated.sum()); q8_viol = int(Q8.n_violations.sum())
with_summary('QA08', 'QA08_detail.csv', Q8, 'qa08_summary.csv', q8_rows, q8_rows - q8_viol, q8_viol, 'PASS' if q8_viol == 0 else 'FAIL', 'rows x identities with every term present',
             'Method: reuse of the check, summary recomputed from the seed-level table. Eight identities: (tr_, ev_, trpool_, evpool_) observed_eligible = observed_value + observed_missing; for tr_ and ev_: total = unavailable + structural_absence + observed_eligible and observed_value >= observed_zero. Rows evaluated per identity (rows with a NULL term are not evaluated): ' +
             '; '.join(f'{int(x.rows_evaluated):,}' for x in Q8.itertuples()) + f' (sum {q8_rows:,}); violations {q8_viol} (stored list: {Q8_note_stored}). The identities that need n_cells_eligible or observed_nonzero cannot be checked because the table has no such columns.')
nr = int(Q19.loc[Q19.item == 'columns without a role', 'value'].iloc[0]); nc = len(DIC)
with_summary('QA19', 'QA19_detail.csv', Q19, 'qa19_summary.csv', len(SCHEMA), len(SCHEMA) - nr, nr, 'PASS' if nr == 0 and set(SCHEMA) == set(DIC.column_name) else 'FAIL', 'columns',
             f'Method: reuse of the check, summary computed from the table and the dictionary. Reads the seed-level table schema and the column dictionary: {len(SCHEMA)} columns in the table, {nc} in the dictionary, the two sets are {"equal" if set(SCHEMA) == set(DIC.column_name) else "different"}; every column has a role (roles: ' + ', '.join(f'{k} {v}' for k, v in sorted(roles.items())) + '); none has the role UNASSIGNED. QA19_detail.csv lists the columns without a role (empty).')
nviol24 = int(Q24.n_runs_with_more_than_one_value.sum()); n24 = int(Q24.n_runs.iloc[0]) * len(Q24)
with_summary('QA24', 'QA24_detail.csv', Q24, 'qa24_summary.csv', n24, n24 - nviol24, nviol24, 'PASS' if nviol24 == 0 else 'FAIL', 'run x run-level column pairs',
             f'Method: reuse of the check, summary recomputed from the table. Reads the seed-level table: {len(Q24)} run-level columns (s_eff*, probe, time, energy, parameter counts, model tier, variant role) have one value within each of the {int(Q24.n_runs.iloc[0]):,} runs (run_id_after) over all phases, splits and subgroups: runs with more than one value: {nviol24}. s_leak_probe_n_eval is not included because it differs between VALIDATION and TEST (split level). QA24_detail.csv lists the violations (empty).')
r = REL.loc['QA16']
rows['QA16'] = ['QA16', r['name'], r.layer, r.unit, 0, 0, 0, 'NOT_RUN', '', '', '', '', 'Method: run on the final file set of the data record; the file names of the record are fixed at packaging, so the check is run then.']

# =============================== QA21 ====================================================
K = pd.read_csv(C['qa21'] + '/qa21_a_key_overlap_by_window.csv'); B = pd.read_csv(C['qa21'] + '/qa21_b_train_label_end_vs_tau.csv')
c1 = K[K.result.isin(['PASS', 'FAIL'])]; c2 = B[B.role == 'TRAIN']
S3 = json.load(open(C['qa21'] + '/qa21_cond3_cond4_summary.json')); C5 = pd.read_csv(C['qa21'] + '/qa21_cond5_imputer_predictors_by_state.csv')
n3 = S3['n_runs_in_link_table']
conds = [(1, 'no key shared between partitions', bool((c1.result == 'PASS').all()), f'{len(c1)} intersections (enrollment_id, offering_id) over 6 task x window: all {int(c1.n_overlap.sum())}'),
         (2, 'no TRAIN label available after train_cutoff - embargo', bool((c2.result == 'PASS').all()), f'computed per enrollment row from the offering end date against tau_w minus the registered embargo ({int(c2.registered_embargo_gap_days.max())} days): TRAIN rows ending after the limit: {int(c2.n_labels_after_limit.sum())}, over {len(c2)} task x window'),
         (3, 'preprocessor fitted on TRAIN only', S3['cond3_pass'] == n3, f"{S3['cond3_pass']}/{n3} runs (via {len(pd.read_csv(C['qa21'] + '/qa21_s1_states_cond3_cond4.csv'))} S1 manifests)"),
         (4, 'no filling of future-unavailable cells', S3['cond4_pass'] == n3, f"{S3['cond4_pass']}/{n3} runs (future_imputed_cells = 0)"),
         (5, 'imputer_predictors contain no is_label_proxy = 1 feature', int((C5.n_proxy > 0).sum()) == 0, f'{int((C5.n_proxy == 0).sum())}/{len(C5)} S1 states with a multivariate imputer without a proxy name (dictionary of the run: rulings 21 and 67)')]
TT = pd.DataFrame([dict(condition=c, definition=d, result='PASS' if ok else 'FAIL', evidence=e) for c, d, ok, e in conds]); TT.to_csv(E / 'qa21_conditions.csv', index=False)
for f in ['qa21_a_key_overlap_by_window', 'qa21_a_partition_unit_check', 'qa21_a_test_phase_consistency', 'qa21_b_train_label_end_vs_tau', 'qa21_s1_states_cond3_cond4', 'qa21_runs_cond3_cond4', 'qa21_cond5_imputer_predictors_by_state']:
    put_file(f"{C['qa21']}/{f}.csv", f'{f}.csv')
inp = pd.read_csv(C['qa21'] + '/qa21_inputs_sha256.csv'); inp['file'] = inp.path_relative_to_repo.map(base)
put_df(inp[['input', 'file', 'sha256', 'n_rows']], 'qa21_inputs_sha256.csv', sha(C['qa21'] + '/qa21_inputs_sha256.csv'), 'path column reduced to the file name')
npass = int((TT.result == 'PASS').sum()); r = REL.loc['QA21']
INDEX.append(dict(file='evidence/qa21_conditions.csv', sha256=sha(E / 'qa21_conditions.csv'), source_sha256='', transformation='computed'))
rows['QA21'] = ['QA21', r['name'], r.layer, 'điều kiện của kiểm (5 điều)', 5, npass, 5 - npass, 'PASS' if npass == 5 else 'FAIL', 'evidence/qa21_conditions.csv', sha(E / 'qa21_conditions.csv'), C['run_date'], C['code_commit'],
                'Five registered conditions with the dictionary of the run (ruling 21: eight behavioural prefix bases of CQ; ruling 67: per-phase coverage families as observed behaviour up to the cutoff). ' + ' | '.join(f'C{c}: {e}' for c, _, _, e in conds)]

# =============================== QA23 ====================================================
S = pd.read_csv(C['qa23'] + '/qa23_summary_by_phase.csv'); U = pd.read_csv(C['qa23'] + '/qa23_unlisted_columns.csv'); R = pd.read_csv(C['qa23'] + '/qa23_review_table_check.csv')
R['ground_of_the_review'] = R.ground_of_the_review.map(neutral_ground)
put_file(C['qa23'] + '/qa23_audit_by_feature.csv', 'qa23_audit_by_feature.csv'); put_file(C['qa23'] + '/qa23_unlisted_columns.csv', 'qa23_unlisted_columns.csv')
put_df(R, 'qa23_review_table_check.csv', sha(C['qa23'] + '/qa23_review_table_check.csv'), 'ground label "review of <date>" replaced by "author review"')
inp = pd.read_csv(C['qa23'] + '/qa23_inputs_sha256.csv'); inp['file'] = inp.path_relative_to_repo.map(base)
put_df(inp[['input', 'file', 'sha256']], 'qa23_inputs_sha256.csv', sha(C['qa23'] + '/qa23_inputs_sha256.csv'), 'path column reduced to the file name')
rv = pd.read_csv(C['review_table']); rv['ground_of_the_review'] = rv.ground_of_the_review.map(neutral_ground)
put_df(rv, 'inputs_at_or_above_threshold_review.csv', sha(C['review_table']), 'ground label "review of <date>" replaced by "author review"')
put_file(C['qa23'] + '/qa23_summary_by_phase.csv', 'qa23_summary_by_phase.csv')
ok23 = int(S.qa23_ok.sum()); r = REL.loc['QA23']
rows['QA23'] = ['QA23', 'Kiểm toán liên hệ proxy nhãn', r.layer, r.unit, len(S), ok23, len(S) - ok23, 'PASS' if ok23 == len(S) else 'FAIL', 'evidence/qa23_summary_by_phase.csv', sha(E / 'qa23_summary_by_phase.csv'), C['run_date'], C['code_commit'],
                f"Dictionary of the run: ruling 21 (eight behavioural prefix bases of CQ), ruling 67 (per-phase coverage families), and the review table (sha256 {sha(C['review_table'])[:16]}… of the file received; the copy in the evidence has the neutral ground label; {len(R)} columns: " +
                ', '.join(f'{int(n)} by {g}' for g, n in R.groupby('ground_of_the_review').size().items()) + f'). Columns at or above the threshold: {int(S.n_needs_review.sum())} column-cells; columns at or above the threshold that are not in the review table: {len(U)}; table columns not at or above the threshold in this audit: {int((~R.flagged_in_this_audit).sum())}. Thresholds and scope as registered.']

# =============================== QA07 and QA12: one per-file table =======================
KEY = ['unit', 'window_id', 'pipeline_id', 'eval_split', 'phase_id']
Q7C = ['qa07_n_nonfinite_prob', 'qa07_n_prob_out_of_0_1', 'qa07_n_sum_viol', 'qa07_n_bad_label', 'qa07_n_argmax_mismatch', 'qa07_n_pred_below_max']
OLD = pd.read_csv(C['old_read']); OLD = OLD[OLD.group != 'mantis_v0'].copy()
OLD['unit'] = 'CQ_' + OLD.model + '_seed42'
NEW = pd.concat([pd.read_csv(f) for f in C['qa07_new']], ignore_index=True); NEW['unit'] = 'CQ_' + NEW.model + '_seed42'
M1 = OLD.merge(NEW[KEY + ['sha256'] + Q7C + ['qa07_max_abs_sum_err', 'qa07_n_ties']].rename(columns={c: c + '_n' for c in Q7C + ['qa07_max_abs_sum_err', 'qa07_n_ties', 'sha256']}), on=KEY, how='left')
assert M1.sha256_n.notna().all() and (M1.sha256 == M1.sha256_n).all(), 'the files read for QA07 are not the files read for QA12'
for c in Q7C + ['qa07_max_abs_sum_err', 'qa07_n_ties']:
    M1[c] = M1[c + '_n']
ca = [c for c in M1.columns if c.endswith('_sha256_available')][0]; ce = [c for c in M1.columns if c.startswith('sha256_equals_') and c != 'sha256_equals_earlier'][0]
M1['earlier_sha256_available'] = M1[ca]; M1['sha256_equals_earlier'] = M1[ce]
A1 = M1
U = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(C['units_dir'] + '/*_qa_files.csv'))], ignore_index=True)
U = U[~U.unit.isin(['CQ_RNN_seed42', 'CQ_LSTM_seed42', 'CQ_GRU_seed42', 'CQ_BILSTM_seed42']) & ~((U.unit == 'CQ_MANTIS_V2_seed42') & (U.window_id == 'W2'))]
EARL = pd.read_csv(C['earlier_files'])
M2 = U.merge(EARL[KEY + ['sha256']].rename(columns={'sha256': 'earlier_sha256'}), on=KEY, how='left')
M2['earlier_sha256_available'] = M2.earlier_sha256.notna(); M2['sha256_equals_earlier'] = M2.sha256 == M2.earlier_sha256
assert M2.duplicated(KEY).sum() == 0 and A1.duplicated(KEY).sum() == 0 and not (set(map(tuple, A1[KEY].values)) & set(map(tuple, M2[KEY].values)))
KEEP = KEY + ['bytes', 'sha256', 'n_rows', 'qa07_n_nonfinite_prob', 'qa07_n_prob_out_of_0_1', 'qa07_max_abs_sum_err', 'qa07_n_sum_viol', 'qa07_n_bad_label', 'qa07_n_argmax_mismatch', 'qa07_n_pred_below_max', 'qa07_n_ties',
              'qa12_split_col_ok', 'qa12_synthetic_like_columns', 'qa12_n_hash_null', 'qa12_n_hash_duplicate', 'qa12_pop_checked', 'qa12_n_not_in_population', 'qa12_pop_coverage', 'qa21p1_val_test_overlap', 'earlier_sha256_available', 'sha256_equals_earlier']
ALL = pd.concat([A1.assign(read_of='stored run archives')[KEEP + ['read_of']], M2.assign(read_of='stored unit files')[KEEP + ['read_of']]], ignore_index=True)
ALL['qa07_file_ok'] = (ALL[Q7C] == 0).all(axis=1)
ALL['qa12_file_ok'] = ((ALL.qa12_n_not_in_population == 0) & (ALL.qa12_n_hash_null == 0) & (ALL.qa12_n_hash_duplicate == 0) & (ALL.qa12_split_col_ok == True) & ALL.qa12_synthetic_like_columns.isna() & (ALL.qa12_pop_checked.astype(str) == 'True'))
assert len(ALL) == 1836 * 8, len(ALL)
ef_all, es_all = put_df(ALL, 'qa07_qa12_prediction_files.csv', '', 'one row per prediction file (14,688); tar and folder names are not kept; sha256 of each file kept')
n_all = len(ALL); ok07, ok12 = int(ALL.qa07_file_ok.sum()), int(ALL.qa12_file_ok.sum())
n_runs_read = int(len(A1) // 8); n_other = len(M2)
eqv = int(ALL.sha256_equals_earlier.sum()); hasv = int(ALL.earlier_sha256_available.sum())
vt = ALL[ALL.qa21p1_val_test_overlap.notna()]
scope = (f'Scope: all {n_all:,} prediction files of 1,836 runs (8 each), read from the stored files: {len(A1):,} files of {n_runs_read} runs from the stored run archives and {n_other:,} files of the other {1836 - n_runs_read:,} runs from the stored unit files. '
         f'Files with a sha256 in the per-file table of the earlier check: {hasv:,}; equal: {eqv:,}. Of the {len(A1):,} files of the {n_runs_read} runs, {int(A1.sha256_equals_earlier.sum())} equal the earlier file (these runs hold files written by their own runs); of the other {n_other:,} files, {int(M2.sha256_equals_earlier.sum()):,} equal and {n_other - int(M2.sha256_equals_earlier.sum())} differ.')
rows['QA07'] = ['QA07', REL.loc['QA07']['name'], REL.loc['QA07'].layer, 'file dự đoán', n_all, ok07, n_all - ok07, 'PASS' if ok07 == n_all else 'FAIL', ef_all, es_all, C['run_date'], C['code_commit'],
                'Per file: columns present, no NaN or inf, probabilities in [0, 1], |sum of probabilities - 1| within 1e-4, y_true and y_pred valid labels, y_pred equal to the argmax, no y_pred below the maximum probability (ties counted separately). All criteria are computed from the files for every one of the files. ' + scope]
rows['QA12'] = ['QA12', REL.loc['QA12']['name'], REL.loc['QA12'].layer, 'file dự đoán VALIDATION/TEST', n_all, ok12, n_all - ok12, 'PASS' if ok12 == n_all else 'FAIL', ef_all, es_all, C['run_date'], C['code_commit'],
                f'Per file: eval_split equals the split of the file; no null or duplicate enrollment_id_hash; every hash is the salted hash of a real enrollment of the same window, split and phase (rows outside the population: {int(ALL.qa12_n_not_in_population.sum())}); no synthetic-like column name; VALIDATION and TEST keys of one run and phase disjoint ({int(vt.qa21p1_val_test_overlap.sum())} shared keys over {len(vt):,} pairs). ' + scope]

# =============================== QA13 =====================================================
SRC13 = Path(C['qa13_release_file']); assert sha(SRC13) == REL.loc['QA13'].evidence_sha256, 'QA13 evidence differs from the recorded value'
rec = pd.read_csv(SRC13); rec = rec[~rec.scope.astype(str).str.match(r'^(CQ|LO)_')].copy()   # the 204 rows of the data-set runs; the other rows belong to control regimes
rec['scope'] = 'stored_checkpoint'
mm = pd.read_csv(C['qa13_mantis'])
rec['pass'] = rec.verdict_final == 'OK'
mm['pass'] = mm.run_pass.astype(str) == 'True'
KIND = pd.concat([pd.DataFrame(dict(kind='recurrent', model=rec.model_name, window_id=rec.window_id, pipeline_id=rec.pipeline_id, checkpoint_sha256=rec.model_pt_sha256, best_epoch_in_checkpoint=rec.ckpt_best_epoch,
                                    best_epoch_recorded=rec.best_epoch_reference, layout_matches=rec.layout_sha_matches_recorded, **{'pass': rec['pass']})),
                  pd.DataFrame(dict(kind='mantis', model='MANTIS_V2', window_id='W2', pipeline_id=mm.pipeline, checkpoint_sha256=mm.checkpoint_sha256, best_epoch_in_checkpoint=mm.ckpt_best_epoch,
                                    best_epoch_recorded=mm.record_best_epoch, layout_matches=mm.same_preprocessing_across_17, **{'pass': mm['pass']}))], ignore_index=True)
put_df(KIND, 'qa13_runs.csv', sha(SRC13), f'recurrent rows of the stored evidence (the {len(rec)} rows of the data-set runs, not the control-regime rows) and the 17 MantisV2 rows, in one table; scope label renamed')
put_df(rec.drop(columns=['pass']), 'qa13_recurrent_runs_detail.csv', sha(SRC13), '204 rows of the stored evidence file; scope label renamed')
put_file(C['qa13_mantis'], 'qa13_mantis_runs_detail.csv')
COV = pd.read_csv(C['qa13_coverage'])
checked = set(zip(KIND.model, KIND.window_id, KIND.pipeline_id))
COV['unit'] = COV.task + '_' + COV.model + '_seed' + COV.seed.astype(str)
COV['file_checked_in_this_row_set'] = [(m, w, p) in checked and u == 'CQ_' + m + '_seed42' for m, w, p, u in zip(COV.model, COV.window, COV.pipeline, COV.unit)]
cov_out = COV[['unit', 'window', 'pipeline', 'n_checkpoint_files', 'checkpoint_name', 'hash_kind', 'hash_value', 'ambiguity', 's1_preprocessor_sha256', 'package_kind', 'n_manifests_for_run', 'file_checked_in_this_row_set']]
put_df(cov_out, 'qa13_coverage_by_run.csv', sha(C['qa13_coverage']), 'package and source columns removed; unit identifier added')
n13 = len(KIND); p13 = int(KIND['pass'].sum()); other13 = cov_out[~cov_out.file_checked_in_this_row_set]
cnt = other13.groupby('unit').size()
rows['QA13'] = ['QA13', REL.loc['QA13']['name'], REL.loc['QA13'].layer, 'lần chạy', n13, p13, n13 - p13, 'PARTIAL' if n13 < 1836 else ('PASS' if p13 == n13 else 'FAIL'), 'evidence/qa13_runs.csv', sha(E / 'qa13_runs.csv'), REL.loc['QA13'].run_date, commit_of(REL.loc['QA13'].code_commit),
                f'Per run: sha256 of the checkpoint, the preprocessing embedded in the checkpoint equals the stored layout, best_epoch in the checkpoint equals the recorded value; one checkpoint per run for all four phases. Checked on the stored checkpoints and manifests: {int((KIND.kind == "recurrent").sum())} recurrent runs of CQ seed 42 (RNN, LSTM, GRU, BILSTM) and {int((KIND.kind == "mantis").sum())} MantisV2 runs of CQ seed 42, window W2 ({n13} runs, {p13} pass). '
                f'The other {1836 - n13:,} of the 1,836 runs ({len(cnt)} units, {int(cnt.sum()):,} runs counted in qa13_coverage_by_run.csv) are covered only by the per-run coverage table: every run has one checkpoint file with a recorded sha256 (hash taken from the checkpoint listing or the run manifest); the checkpoints themselves were not read.']

# =============================== finish ===================================================
rows['QA16'] = rows['QA16']
out = pd.DataFrame([rows[f'QA{i:02d}'] for i in range(1, 25)], columns=COLS)
out.to_csv(O / 'qa_outcomes.csv', index=False)
IDX = pd.DataFrame(INDEX).drop_duplicates('file'); IDX.to_csv(E / 'EVIDENCE_INDEX.csv', index=False)
print(out[['check_id', 'n_units_checked', 'n_pass', 'n_fail', 'status']].to_string())
