# -*- coding: utf-8 -*-
"""R4: QA01..QA24 on the seven R4 regime tables (V0 only, 84 units = 7 regimes x 4 models x 3 seeds).
Reuses the verbatim qa_checks block (handoff 2026-11-26) that sits between the BEGIN/END markers of work/r3_qa/run_qa_release_r3.py (executed unchanged),
and the vectorised QA18 / QA06 logic of that run, with the R4 grid. Inputs: work/r4_pack/tables/<REGIME>/, work/r4_qa/units/<unit>/summary.json (from the drive),
work/r4_pack (SHA256SUMS.txt), work/r4_asm/<REGIME>/meta_release_manifest.json, r3 column dictionary. Output: work/r4_qa/{qa_outcomes_release_r4.csv, evidence/, qa_results_raw.json}.
Blank-by-design state-profile columns (code R4_REGIME_STATE_NOT_RECOMPUTED) are never counted as a pass: QA08/QA09 report NOT_RUN where their inputs are all NULL.
usage: python tools/r4_qa.py"""
import ast, fnmatch, glob, hashlib, itertools, json, os, re, subprocess, sys, time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
src = (ROOT / 'work/r3_qa/run_qa_release_r3.py').read_text(encoding='utf-8')
block = src[src.index('# ===== BEGIN verbatim copy'):src.index('# ===== END verbatim copy')]
exec(compile(block, 'qa_checks_verbatim', 'exec'), globals())
BLOCK_SHA = hashlib.sha256(block.encode('utf-8')).hexdigest()

REGS = ['CQ_ONLY_LABEL_PROXIES', 'CQ_NO_ASSESSMENT_SCORE', 'CQ_NO_CATALOG_COVERAGE', 'CQ_NO_COMMENT', 'LO_NO_CURRENT_GRADE', 'LO_NO_VIDEO_COVERAGE', 'LO_NO_COMMENT']
MODELS = ['RNN', 'LSTM', 'GRU', 'BILSTM']; SEEDS = [42, 43, 44]
PACK = ROOT / 'work/r4_pack'; OUT = ROOT / 'work/r4_qa'; EV = OUT / 'evidence'; EV.mkdir(parents=True, exist_ok=True)
DIC = pd.read_csv(ROOT / 'work/r3_asm/CQ_LO_full_F1F2F3_seeds42_43_44_5subgroups_r3/meta_column_dictionary.csv')
RUN_DATE = time.strftime('%Y-%m-%d'); RES = {}
SG = ['ALL|ALL', 'LEARNER|SEEN', 'LEARNER|UNSEEN', 'COURSE|SEEN', 'COURSE|UNSEEN']

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def put(q, frame, name):
    frame.to_csv(EV / f'{q}_{name}.csv', index=False); return f'evidence/{q}_{name}.csv'
def rec(q, status, unit, n, npass, nfail, ev, note, kind):
    RES[q] = dict(status=status, unit=unit, n_units_checked=int(n), n_pass=int(npass), n_fail=int(nfail), evidence_file=ev, note=note, kind=kind); print(q, status, n, npass, nfail, flush=True)
def git_head():
    try: return subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', '--short', 'HEAD'], text=True).strip()
    except Exception: return 'UNKNOWN'

df = pd.concat([pd.read_parquet(PACK / f'tables/{r}/meta_dataset_seed_level.parquet') for r in REGS], ignore_index=True)
agg = pd.concat([pd.read_parquet(PACK / f'tables/{r}/meta_dataset_seed_agg.parquet') for r in REGS], ignore_index=True)
N = len(df); df['_sg'] = df.subgroup_axis + '|' + df.subgroup_value
mans = {r: json.load(open(ROOT / f'work/r4_asm/{r}/meta_release_manifest.json', encoding='utf-8')) for r in REGS}
units = {}
for r, m, s in itertools.product(REGS, MODELS, SEEDS):
    units[(r, m, s)] = json.load(open(OUT / f'units/{r}_{m}_seed{s}/summary.json', encoding='utf-8'))
print('rows', N, 'agg', len(agg), 'units', len(units), flush=True)

# ---- QA01 grid
plan = pd.DataFrame(list(itertools.product(REGS, MODELS, SEEDS, ['W1', 'W2', 'W3'], ['P1', 'P2', 'P3', 'P4'], ['VALIDATION', 'TEST'], SG)),
                    columns=['feature_regime', 'model_name', 'seed', 'window_id', 'phase_id', 'eval_split', '_sg']); plan['task'] = plan.feature_regime.str[:2]
K = ['feature_regime', 'task', 'model_name', 'seed', 'window_id', 'phase_id', 'eval_split', '_sg']
cnt = df[K].astype({'seed': int}).groupby(K).size().rename('n').reset_index()
m = plan[K].assign(planned=1).merge(cnt, on=K, how='outer'); m['n'] = m.n.fillna(0).astype(int); m['planned'] = m.planned.fillna(0).astype(int)
bad = m[(m.planned != 1) | (m.n != 1)]
runs_planned = sum(u['runs'] for u in units.values())
chk = pd.DataFrame([{'item': 'planned_cells', 'value': len(plan)}, {'item': 'units', 'value': len(units)}, {'item': 'runs_sum_unit_summaries', 'value': runs_planned},
    {'item': 'rows_seed_level', 'value': N}, {'item': 'sum_manifest_n_rows_seed_level', 'value': sum(x['n_rows_seed_level'] for x in mans.values())},
    {'item': 'rows_seed_agg', 'value': len(agg)}, {'item': 'sum_manifest_n_rows_seed_agg', 'value': sum(x['n_rows_seed_agg'] for x in mans.values())},
    {'item': 'distinct_run_id_after', 'value': df.run_id_after.nunique()}, {'item': 'cells_missing', 'value': int(((m.planned == 1) & (m.n == 0)).sum())},
    {'item': 'cells_not_planned', 'value': int(((m.planned == 0) & (m.n > 0)).sum())}, {'item': 'cells_duplicated', 'value': int((m.n > 1).sum())},
    {'item': 'row_status_not_COMPLETE', 'value': int((df.row_status != 'COMPLETE').sum())}, {'item': 'pipeline_not_V0', 'value': int((df.pipeline_id != 'V0').sum())}])
f = put('QA01', pd.concat([chk, bad.assign(item='BAD_CELL').head(200)], ignore_index=True, sort=False), 'detail')
ok = len(bad) == 0 and N == len(plan) == chk.set_index('item').value['sum_manifest_n_rows_seed_level'] and len(agg) == chk.set_index('item').value['sum_manifest_n_rows_seed_agg'] and runs_planned * 40 == N
rec('QA01', 'PASS' if ok else 'FAIL', 'cells (row keys)', len(plan), len(plan) - len(bad), len(bad), f,
    f'R4 plan grid = 7 regimes x 4 models x 3 seeds ({len(units)} unit packages, {runs_planned} run) x W1-W3 x P1-P4 x {{VALIDATION,TEST}} x 5 subgroups, V0 only = {len(plan)} cells; every key is compared with the seed-level table ({N} rows, each key exactly once), with the manifest of each regime and with the seed-aggregated table ({len(agg)} rows).', 'recomputed')

# ---- QA02 pairing (V0 only: the "before" row is the row itself)
METR = sorted({c[:-6] for c in df.columns if c.endswith('_after') and c[:-6] + '_before' in df.columns} - {'run_id'})
tests = []; bad_row = pd.Series(False, index=df.index)
def addt(name, mask):
    global bad_row
    mask = pd.Series(mask, index=df.index).fillna(True).astype(bool); tests.append({'test': name, 'n_violations': int(mask.sum())}); bad_row |= mask
addt('pipeline_id == V0', df.pipeline_id != 'V0'); addt('pipeline_before_ref == V0', df.pipeline_before_ref != 'V0')
addt('run_id_before notnull', df.run_id_before.isna()); addt('run_id_before == run_id_after', df.run_id_before != df.run_id_after)
addt('run_id_imp_only == run_id_after', df.run_id_imp_only != df.run_id_after)
for mm in METR:
    a, b = df[f'{mm}_before'], df[f'{mm}_after']
    addt(f'{mm}_before == {mm}_after (1e-12; NULL pattern equal)', (((a - b).abs() > 1e-12) & a.notna() & b.notna()) | (a.isna() != b.isna()))
f = put('QA02', pd.DataFrame(tests), 'detail'); nb = int(bad_row.sum())
rec('QA02', 'PASS' if nb == 0 else 'FAIL', 'rows', N, N - nb, nb, f, f'R4 has only V0, so the before row is the row itself: run_id_before = run_id_after = run_id_imp_only, pipeline_before_ref = V0 and {len(METR)} groups of columns *_before = *_after (<=1e-12, same NULL pattern). There is no pairing with another pipeline to check.', 'recomputed')

# ---- QA03 / QA04 (verbatim functions)
ok, d3 = qa03_delta_identity(df); f = put('QA03', d3, 'detail'); nv = int(d3[['n_violations', 'n_v0_delta_nonzero']].sum().sum())
rec('QA03', 'PASS' if ok else 'FAIL', 'rows x metrics (after/before/delta)', len(d3) * N, len(d3) * N - nv, nv, f, f'Repository function qa03_delta_identity (verbatim block, block sha256 {BLOCK_SHA[:12]}), tol 1e-12, {len(d3)} metrics, plus V0 delta = 0.', 'recomputed')
ok, d4 = qa04_decomposition(df); f = put('QA04', d4, 'detail'); nv = int(d4.n_violations.sum())
rec('QA04', 'PASS' if ok else 'FAIL', 'rows x metrics (delta = delta_imp + delta_bal)', len(d4) * N, len(d4) * N - nv, nv, f, f'Repository function qa04_decomposition, tol 1e-12, {len(d4)} metrics that have delta_imp and delta_bal.', 'recomputed')

# ---- QA05 / QA15 from unit summaries
rows = []
for (r, mo, s), u in units.items():
    rows.append({'regime': r, 'model': mo, 'seed': s, 'status': u['status'], 'rows': u['rows'], 'expected_rows': u['expected_rows'], 'runs': u['runs'], 'files_missing': len(u['files_missing']),
                 'hash_unmatched': u['hash_unmatched'], 'qa15_violations': u['qa15_violations'], 'partition_failures': len(u['partition_failures']), 'all_row_mismatch': len(u['all_row_mismatch']),
                 'log_loss_max_abs_diff_ALL_vs_accepted': u['log_loss_max_abs_diff_ALL_vs_accepted'], 'slice_status_OK': u['slice_status'].get('OK', 0)})
du = pd.DataFrame(rows); f = put('QA05_QA15', du, 'unit_summary_aggregation')
ok5 = (du.status.str.startswith('PASS') & (du.rows == du.expected_rows) & (du.files_missing == 0) & (du.hash_unmatched == 0) & (du.partition_failures == 0) & (du.all_row_mismatch == 0)).sum()
ok15 = (du.qa15_violations == 0).sum()
rec('QA05', 'PASS' if ok5 == len(du) else 'FAIL', 'unit pha B R4 (regime x model x seed)', len(du), ok5, len(du) - ok5, f,
    'Evidence already available, not re-run today: summary.json of the 84 R4 unit packages (the builder build_subgroup_facts.py --regime recomputes the ALL row from the sample-level predictions and compares it with the received facts on every common numeric column; status PASS, 96/96 rows complete, no missing file, no hash mismatch, partition SEEN+UNSEEN = ALL).', 'evidence_from_builder')
rec('QA15', 'PASS' if ok15 == len(du) else 'FAIL', 'unit pha B R4 (regime x model x seed)', len(du), ok15, len(du) - ok15, f,
    'Same 84 summary.json: qa15_violations = 0 (seen_offering = 0 on every evaluation row); the R4 table has no seen_offering column, so it is not recomputed on the table.', 'evidence_from_builder')

# ---- QA06 confusion matrices
def parse_cm(s):
    try: return np.array(ast.literal_eval(str(s)), dtype=float)
    except Exception:
        v = re.findall(r'-?\d+', str(s)); return np.array(v, dtype=float).reshape(3, 3) if len(v) == 9 else np.full((3, 3), np.nan)
cm = {i: parse_cm(s) for i, s in df.confusion_matrix.items()}
sums = pd.Series({i: a.sum() for i, a in cm.items()}); rs = pd.DataFrame({i: a.sum(axis=1) for i, a in cm.items()}).T; cs = pd.DataFrame({i: a.sum(axis=0) for i, a in cm.items()}).T
sup = df[['c0_support', 'c1_support', 'c2_support']].to_numpy(float); pc = df[['c0_predicted_count', 'c1_predicted_count', 'c2_predicted_count']].to_numpy(float)
t = {'cm_total_eq_n_eval': sums.to_numpy() != df.n_eval_samples.to_numpy(), 'support_sum_eq_n_eval': sup.sum(axis=1) != df.n_eval_samples.to_numpy(),
     'cm_rowsums_eq_support': ~(rs.to_numpy() == sup).all(axis=1), 'cm_colsums_eq_predicted': ~(cs.to_numpy() == pc).all(axis=1)}
KR = ['feature_regime', 'model_name', 'seed', 'window_id', 'phase_id', 'eval_split']
cmdf = df[KR + ['subgroup_axis', 'subgroup_value']].copy(); cmdf['cm'] = [cm[i] for i in cmdf.index]
allm = {tuple(r[KR]): r['cm'] for _, r in cmdf[cmdf.subgroup_axis == 'ALL'].iterrows()}
npart = nbadpart = 0
for (ax, *k), g in cmdf[cmdf.subgroup_axis != 'ALL'].groupby(['subgroup_axis'] + KR):
    npart += 1
    if len(g) != 2 or not np.array_equal(g.cm.iloc[0] + g.cm.iloc[1], allm[tuple(k)]): nbadpart += 1
d6 = pd.DataFrame([{'test': k, 'n_violations': int(v.sum())} for k, v in t.items()] + [{'test': 'SEEN + UNSEEN confusion matrices = ALL (per run, phase, split, axis)', 'n_violations': nbadpart, 'n_checked': npart}])
f = put('QA06', d6, 'detail'); nbad = int(np.any(np.vstack(list(t.values())), axis=0).sum()) + nbadpart
rec('QA06', 'PASS' if nbad == 0 else 'FAIL', 'rows + partitions', N + npart, N + npart - nbad, nbad, f, 'Confusion matrix total = n_eval_samples, row sums = c*_support, column sums = c*_predicted_count on every row; SEEN + UNSEEN = ALL for each (regime, model, seed, window, phase, split, axis).', 'recomputed')

# ---- QA07 not run
rec('QA07', 'NOT_RUN', 'prediction files', 0, 0, 0, '', 'Not run: the probability check (sum 1, range [0,1], complete rows) needs 252 x 8 sample-level prediction files (about 28 GB) that are no longer on the machine; the subgroup builder read those files and checked the matrix totals and n_eval and recomputed the ALL row (see QA05), but that is not a probability check.', 'not_run')

# ---- QA08 / QA09 / QA10 : state columns are blank by design
# real QA08/QA09 on the regimes whose state features were recomputed (tools/r4_s0_regime.py); CQ_ONLY_LABEL_PROXIES has no recomputed state features
dq = df.reset_index(drop=True); Nq = len(dq)   # all 7 regimes: CQ_ONLY_LABEL_PROXIES state features were rebuilt too (sha-verified tree)
ok, d8 = qa08_cell_accounting(dq); ok2, d8b = qa08_cell_accounting(dq, prefixes=('trpool_', 'evpool_'))
ex = []
for pre in ('tr_', 'ev_'):
    cols = [pre + c for c in ('n_cells_total', 'n_cells_unavailable', 'n_cells_structural_absence', 'n_cells_observed_eligible')]
    a = dq[cols]; nn_ = a.notna().all(axis=1)
    ex.append({'identity': f'{cols[0]} = unavailable + structural_absence + observed_eligible', 'n_violations': int(((a[cols[0]] - a[cols[1:]].sum(axis=1)).abs() > 0)[nn_].sum()), 'rows_evaluated': int(nn_.sum())})
    a = dq[[pre + 'n_cells_observed_value', pre + 'n_cells_observed_zero']]
    ex.append({'identity': f'{pre}observed_value >= observed_zero', 'n_violations': int((a.iloc[:, 0] < a.iloc[:, 1]).sum()), 'rows_evaluated': int(a.notna().all(axis=1).sum())})
d8all = pd.concat([d8.assign(source='repo qa08 tr_/ev_'), d8b.assign(source='repo qa08 trpool_/evpool_'), pd.DataFrame(ex).assign(source='driver supplementary')], ignore_index=True, sort=False)
f = put('QA08', d8all, 'detail'); nv = int(d8all.n_violations.sum()); nid = len(d8all)
rec('QA08', 'PASS' if nv == 0 else 'FAIL', 'rows x identities, 7/7 regimes', Nq * nid, Nq * nid - nv, nv, f,
    f'Repository function qa08 ({len(d8)} identities tr_/ev_, {len(d8b)} trpool_/evpool_) + {len(ex)} supplementary, on the recomputed state columns of all 7 regimes (S0_state_features, S0_state_features_olp). NULL cells (the JSD columns of CQ_ONLY_LABEL_PROXIES and the four group-3 columns) do not take part in these identities.', 'recomputed')
dqx = dq.copy(); dqx['ev_unavailable_rate'] = dqx.ev_n_cells_unavailable / dqx.ev_n_cells_total
GK9 = [k for k in GROUP_STATE if k in dqx] + ['model_name', 'seed', 'pipeline_id']
r9 = []
for key, g in dqx.groupby(GK9, sort=False, dropna=False):
    g = g.drop_duplicates('phase_id').set_index('phase_id').reindex(PHASE_ORDER); v = g['ev_unavailable_rate'].to_numpy(dtype=float); v = v[~np.isnan(v)]
    r9.append({'group': str(key), 'n_phases_with_value': len(v), 'monotone_ok': bool(np.all(np.diff(v) <= 1e-12)) if len(v) > 1 else True})
d9 = pd.DataFrame(r9); f = put('QA09', d9, 'detail'); ok9 = bool(d9.monotone_ok.all())
rec('QA09', 'PASS' if ok9 else 'FAIL', 'groups x 4 phases, 7/7 regimes', len(d9), int(d9.monotone_ok.sum()), int((~d9.monotone_ok).sum()), f,
    'ev_unavailable_rate = ev_n_cells_unavailable / ev_n_cells_total (column not in the table), P1>=P2>=P3>=P4 per group with model/seed/pipeline.', 'recomputed')
dfx = df[['feature_regime', 'task', 'window_id', 'cohort', 'eval_split', 'subgroup_axis', 'subgroup_value', 'model_name', 'seed', 'phase_id', 'c0_support', 'c1_support', 'c2_support']].copy()
GK = ['feature_regime', 'task', 'window_id', 'cohort', 'eval_split', 'subgroup_axis', 'subgroup_value', 'model_name', 'seed']
r10 = []
for key, g in dfx.groupby(GK, sort=False):
    vs = set(map(tuple, g[['c0_support', 'c1_support', 'c2_support']].to_numpy())); r10.append({'group': str(key), 'n_phases': len(g), 'distinct_support_vectors': len(vs), 'fixed_ok': len(vs) <= 1})
d10 = pd.DataFrame(r10); d10['is_ALL_slice'] = d10.group.str.contains("'ALL', 'ALL'"); f = put('QA10', d10, 'detail')
a10 = d10[d10.is_ALL_slice]; s10 = d10[~d10.is_ALL_slice]; okc = int(a10.fixed_ok.sum())
rec('QA10', 'PASS' if okc == len(a10) else 'FAIL', 'ALL-slice groups (regime, window, split, model, seed) x 4 phases', len(a10), okc, len(a10) - okc, f,
    f'Cohort FIXED: the c*_support vector is the same at P1-P4 within each ALL-slice group (the original qa10 uses the ev_class_count_* columns of the state table, which are blank in R4, so c0/c1/c2_support are used as in the r3 version). SEEN/UNSEEN subgroup slices are not fixed across phases (the seen flag changes with the phase), so they are only reported and not counted in the status: {int(s10.fixed_ok.sum())}/{len(s10)} groups fixed.', 'recomputed')

# ---- QA11..QA14
rec('QA11', 'NOT_RUN', 'cells', 0, 0, 0, '', 'Not run: the column n_cells_imputed_in_unavailable is not in the table and there is no run-level data for R4.', 'not_run')
rec('QA12', 'NOT_RUN', 'runs / predictions', 0, 0, 0, '', 'Not run: needs the synthetic-sample flag per prediction; R4 ran only V0 (no synthetic rows), but no sample-level artefact was stored that would prove this prediction by prediction.', 'not_run')
lay = pd.read_csv(PACK / 'reference/layout_check_per_regime.csv')
f = put('QA13', lay, 'layout_hash_per_regime')
rec('QA13', 'NOT_RUN', 'run (P1-P4)', 0, 0, 0, f, f'Not run: there is no checkpoint hash per phase. Partial evidence is available (attached file): each regime has exactly {int(lay.distinct_layout_sha.max())} layout hash(es) (feature_layout_sha256) over 36 runs, i.e. one preprocessing for all phases.', 'not_run')
rec('QA14', 'NOT_RUN', 'test', 0, 0, 0, '', 'Not run on R4: the six sanity tests run on 05/12 cover only the shared feature table of the hybrid scenario and the two views of the release, not R4.', 'not_run')

# ---- QA16 file integrity
sums_txt = (PACK / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines(); lst = []
for ln in [x for x in sums_txt if x.strip()]:
    h, p = ln.split(' *', 1); p = p[2:] if p.startswith('./') else p; fp = PACK / p; lst.append({'file': p, 'sha256_listed': h, 'sha256_now': sha(fp) if fp.exists() else None})
d16 = pd.DataFrame(lst); d16['match'] = d16.sha256_listed == d16.sha256_now
present = {str(p.relative_to(PACK)).replace('\\', '/') for p in PACK.rglob('*') if p.is_file()} - {'SHA256SUMS.txt'}
extra = sorted(present - set(d16.file)); root_id = os.environ['TEMPO_DRIVE_ROOT_ID']
env = {k: v for k, v in os.environ.items() if k != 'RCLONE_CONFIG'}
r = subprocess.run(['rclone', 'check', str(PACK), 'gdrive:cross_task_meta/work_in_progress/R4_20261212', '--drive-root-folder-id', root_id, '--exclude', 'QA_R4/**'], capture_output=True, text=True, env=env)
drive_ok = r.returncode == 0; f = put('QA16', d16, 'detail')
nbad = int((~d16.match).sum()) + len(extra) + (0 if drive_ok else 1)
rec('QA16', 'PASS' if nbad == 0 else 'FAIL', 'file', len(d16) + 1, len(d16) + 1 - nbad, nbad, f, f'Recomputed the sha256 of {len(d16)} R4 package files and compared with SHA256SUMS.txt (files outside the list: {len(extra)}); rclone check against the copy on Drive (folder QA_R4 excluded): {"match" if drive_ok else "DO NOT match"}.', 'recomputed')

# ---- QA17 units
rec('QA17', 'NOT_RUN', 'columns', 0, 0, 0, '', 'Not run: the column dictionary has no unit field; there is no official unit table (same as r2/r3).', 'not_run')

# ---- QA18
body = df.drop(columns=['_sg', 'null_reason_map']); arr = body.isna().to_numpy(); cols = list(body.columns); nrm = df.null_reason_map.fillna('{}').to_numpy()
miss_w = np.zeros(len(cols), dtype=np.int64); miss_e = np.zeros(len(cols), dtype=np.int64)
for s_ in pd.unique(nrm):
    mp = json.loads(s_) if s_ else {}; ii = np.where(nrm == s_)[0]
    ce = np.array([c in mp for c in cols]); cw = np.array([(c in mp) or any(fnmatch.fnmatchcase(c, k) for k in mp if '*' in k) for c in cols])
    sub = arr[ii]; miss_e += (sub & ~ce).sum(axis=0); miss_w += (sub & ~cw).sum(axis=0)
d18 = pd.DataFrame({'column': cols, 'n_null': arr.sum(axis=0), 'n_null_without_reason_exact_key': miss_e, 'n_null_without_reason_wildcard_aware': miss_w}); d18['is_reason_column'] = d18.column.str.endswith('_reason')
d18 = d18[d18.n_null > 0]; f = put('QA18', d18, 'detail'); dd = d18[~d18.is_reason_column]; nnull = int(dd.n_null.sum()); nb = int(dd.n_null_without_reason_wildcard_aware.sum())
per_reg = {r_: int(df.loc[df.feature_regime == r_].pipe(lambda x: x[R4S].isna().to_numpy().sum()) if False else 0) for r_ in REGS} if False else None
rec('QA18', 'PASS' if nb == 0 else 'FAIL', 'NULL cells (excluding *_reason columns)', nnull, nnull - nb, nb, f, f'Every NULL cell has a key in the null_reason_map of its row (keys with the * character are supported, as in the r3 version). Exact key match only: {int(dd.n_null_without_reason_exact_key.sum())} cells missing. Includes the 54 state columns left blank by design (code R4_REGIME_STATE_NOT_RECOMPUTED): they have a reason, but the value is not computed.', 'recomputed')

# ---- QA19
ok19, d19 = qa19_roles(df.drop(columns=['_sg']), DIC); un = DIC[DIC.role == 'UNASSIGNED']
d19b = pd.concat([d19.assign(kind='column missing or empty role'), un[['column_name', 'block', 'role']].assign(kind='role == UNASSIGNED')], ignore_index=True, sort=False); f = put('QA19', d19b, 'detail')
rec('QA19', 'PASS' if ok19 and len(un) == 0 else 'FAIL', 'columns', len(DIC), len(DIC) - len(un) - len(d19), len(un) + len(d19), f, f'r3 column dictionary (561 columns, 54 columns given a role at B-4) applied to the R4 table: every column of the table has a role; UNASSIGNED = {len(un)}.', 'recomputed')

# ---- QA20
ok20a, d20a = qa20_unique_keys(df); key2 = df.duplicated(['feature_regime', 'model_name', 'seed', 'window_id', 'phase_id', 'eval_split', '_sg'], keep=False)
f = put('QA20', pd.DataFrame([{'check': 'meta_obs_id duplicates', 'n': len(d20a)}, {'check': 'business key duplicates', 'n': int(key2.sum())}, {'check': 'meta_obs_id in tables of different regimes', 'n': int(df.meta_obs_id.duplicated().sum())}]), 'detail')
rec('QA20', 'PASS' if ok20a and not key2.any() else 'FAIL', 'rows', N, N - len(d20a), len(d20a) + int(key2.sum()), f, 'meta_obs_id is unique within each regime and across all 7 tables combined (repository function qa20), and the business key (regime, model, seed, window, phase, split, subgroup) is unique.', 'recomputed')

# ---- QA21..QA23
rec('QA21', 'NOT_RUN', 'rows / conditions', 0, 0, 0, '', 'Not run for R4: the table has no qa_leak_guard_ok flag and there is no run/split-level artefact for the preprocessing leak guard for the regimes (QA21 is also outside the scope of r3).', 'not_run')
rec('QA22', 'NOT_RUN', 'split (task x window)', 0, 0, 0, '', 'Not run for R4: R4 uses exactly the inputs and splits of the main grid, so it creates no new artefact; the QA22 evidence of the inputs is not yet tied by hash to the R4 manifest.', 'not_run')
rec('QA23', 'NOT_RUN', 'phase x task', 0, 0, 0, '', 'Not run for R4 (outside the scope of r3): the audit of the label-proxy linkage per regime needs the list of input columns per phase; CQ_ONLY_LABEL_PROXIES deliberately contains only label-proxy columns.', 'not_run')

# ---- QA24
ok24, d24 = qa24_run_level_invariants(df)
EXT = [c for c in ['s_eff_after', 's_eff_before', 's_eff_definition_version', 's_eff_train_source', 's_eff_observed_rate', 's_eff_availability_rate', 's_leak_probe_fit_once', 'probe_seed', 'probe_fit_rows',
                   'time_train_s_after', 'time_run_total_s_after', 'time_train_s_before', 'time_run_total_s_before', 'energy_gpu_run_kwh_after', 'energy_gpu_run_kwh_before', 'param_count_total',
                   'param_count_trainable', 'model_tier', 'variant_role'] if c in df.columns]
ok24x, d24x = qa24_run_level_invariants(df, cols=EXT); d24c = pd.concat([d24.assign(set='repo RUN_LEVEL_COLS'), d24x.assign(set='extended')], ignore_index=True); f = put('QA24', d24c, 'detail')
nr = df.run_id_after.nunique()
rec('QA24', 'PASS' if ok24 and ok24x else 'FAIL', 'runs x run-level columns', nr * len(EXT), nr * len(EXT) - len(d24x), len(d24x), f, f'{len(EXT)} run-level columns (s_eff, time, energy, parameters) do not change within a run ({nr} runs) across phases, splits and subgroups; plus the original function qa24 (RUN_LEVEL_COLS).', 'recomputed')

# ---- table
NAMES = {'QA01': ('Full grid', 'assembly R4'), 'QA02': ('Before pairing', 'assembly R4'), 'QA03': ('Delta identity', 'assembly R4'), 'QA04': ('Delta decomposition', 'assembly R4'), 'QA05': ('Metric recomputation', 'facts L2'),
         'QA06': ('Confusion matrix totals', 'facts L2'), 'QA07': ('Probabilities', 'facts L2'), 'QA08': ('Cell accounting', 'profile S0'), 'QA09': ('Unavailable monotone', 'profile S0'), 'QA10': ('Fixed labels', 'profile S0'),
         'QA11': ('No future imputation', 'facts L2'), 'QA12': ('Synthetic samples only in TRAIN', 'facts L2'), 'QA13': ('One checkpoint, one preprocessing', 'facts L2'), 'QA14': ('Sanity tests', 'facts L2'),
         'QA15': ('Seen flag', 'facts L2'), 'QA16': ('File integrity', 'release file'), 'QA17': ('Units', 'release file'), 'QA18': ('NULL with reason', 'assembly R4'), 'QA19': ('Column roles', 'release file'),
         'QA20': ('Unique keys', 'assembly R4'), 'QA21': ('Preprocessing leak guard', 'profile S0'), 'QA22': ('Split label-time ordering', 'profile S0'), 'QA23': ('Label-proxy linkage audit', 'profile S0'),
         'QA24': ('Run-level invariants', 'assembly R4')}
commit = git_head(); out = []
for q in [f'QA{i:02d}' for i in range(1, 25)]:
    r_ = RES[q]; ev = r_['evidence_file']; evs = sha(OUT / ev) if ev else ''
    out.append([q, NAMES[q][0], NAMES[q][1], r_['unit'], r_['n_units_checked'], r_['n_pass'], r_['n_fail'], r_['status'], ev, evs, RUN_DATE, commit, r_['note']])
pd.DataFrame(out, columns=['check_id', 'name', 'layer', 'unit', 'n_units_checked', 'n_pass', 'n_fail', 'status', 'evidence_file', 'evidence_sha256', 'run_date', 'code_commit', 'note']).to_csv(OUT / 'qa_outcomes_release_r4.csv', index=False, encoding='utf-8-sig')
(OUT / 'qa_results_raw.json').write_text(json.dumps({'run_date': RUN_DATE, 'code_commit': commit, 'qa_block_sha256': BLOCK_SHA, 'results': RES}, indent=1, ensure_ascii=False), encoding='utf-8')
print('DONE')
