# -*- coding: utf-8 -*-
"""QA12 (synthetic samples only in TRAIN) at prediction level, plus the VALIDATION/TEST key-disjointness part of QA21, for the CQ seed-42 runs stored as one archive per run in the remote store.
Procedure of qa_pred_audit.py of this folder, adapted to the per-run archive layout of the run folders.
Streams every run archive from the remote store (read-only, nothing written to disk), checks each VALIDATION/TEST prediction file in memory:
  - eval_split column equals the file split; no null/duplicate enrollment hash; no synthetic-like column name;
  - every enrollment_id_hash is the salted hash of a real enrollment of the same (window, split, phase) (salts are read into memory only, never printed or stored);
  - row count equals the count recorded in run_manifest.json; VALIDATION and TEST keys of one (run, phase) are disjoint;
  - sha256 of the file, compared with the sha256 recorded for the same file in the per-file tables of the earlier check (when given).
Env: TEMPO_SEEN_FLAGS_TEMPLATE (path of the seen-flags table, '{task}' is replaced), TEMPO_STORE_CMD (command prefix of the remote-store client, including the root of the store), TEMPO_STORE_REMOTE (name of the remote), TEMPO_QA12_BASE (folder that holds the run-archive folders),
     TEMPO_QA12_DIR_RECURRENT, TEMPO_QA12_DIR_MANTIS_W2, TEMPO_QA12_DIR_MANTIS_V0 (folder names), TEMPO_QA12_PATTERN_RECURRENT, TEMPO_QA12_PATTERN_MANTIS_W2, TEMPO_QA12_PATTERN_MANTIS_V0 (regular expressions of the archive paths; groups: window, pipeline, model),
     TEMPO_SALT_FILES (';'-separated files that hold the salts; read into memory only; not needed with --qa07-only).
usage: python qa12_runs.py --out OUT_DIR [--earlier-files-dir DIR] [--only recurrent|mantis_w2|mantis_v0] [--qa07-only]"""
import argparse, hashlib, io, json, os, re, shlex, subprocess, sys, tarfile, time
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True); ap.add_argument('--earlier-files-dir', default=None); ap.add_argument('--only', default=None); ap.add_argument('--limit', type=int, default=None); ap.add_argument('--qa07-only', action='store_true')
a = ap.parse_args()
WORK = Path(os.environ['TEMPO_WORK_ROOT']).as_posix()
RC = shlex.split(os.environ['TEMPO_STORE_CMD']); REMOTE = os.environ['TEMPO_STORE_REMOTE']
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
B = os.environ['TEMPO_QA12_BASE']
# folders and archive-path patterns of the three groups (read from the environment; no default is built in)
GROUP_DIRS = {k: os.environ[v] for k, v in (('recurrent', 'TEMPO_QA12_DIR_RECURRENT'), ('mantis_w2', 'TEMPO_QA12_DIR_MANTIS_W2'), ('mantis_v0', 'TEMPO_QA12_DIR_MANTIS_V0'))}
PAT = {k: os.environ[v] for k, v in (('recurrent', 'TEMPO_QA12_PATTERN_RECURRENT'), ('mantis_w2', 'TEMPO_QA12_PATTERN_MANTIS_W2'), ('mantis_v0', 'TEMPO_QA12_PATTERN_MANTIS_V0'))}
CLASSES = ['c0', 'c1', 'c2']; TOL = 1e-4
SALTS = [x for x in os.environ.get('TEMPO_SALT_FILES', '').split(';') if x]   # files that hold the salts; values are read into memory only
SYN_NAME = re.compile(r'synth|smote|augment|generated|is_syn|ledger', re.I)
SALT_VALUES = [Path(f).read_bytes().decode('utf-8').rstrip('\n') for f in SALTS if Path(f).exists()]
flags = None if a.qa07_only else pd.read_parquet(os.environ['TEMPO_SEEN_FLAGS_TEMPLATE'].format(task='CQ'), columns=['window_id', 'split_name', 'phase_id', 'enrollment_id'])
POP = {}


def log(m):
    print(time.strftime('%T'), m, flush=True)


def hkey(h):
    return int(h[:15], 16)


def ids_of(w, split, phase):
    return flags[(flags.window_id == w) & (flags.split_name == split) & (flags.phase_id == phase)].enrollment_id.astype(str)


def population(si, w, split, phase):
    k = (si, w, split, phase)
    if k not in POP:
        ids = ids_of(w, split, phase)
        keys = np.fromiter((hkey(hashlib.sha256(f'{SALT_VALUES[si]}|{v}'.encode()).hexdigest()) for v in ids), dtype=np.int64, count=len(ids))
        if len(np.unique(keys)) != len(keys):
            raise RuntimeError('60-bit key collision in a population')
        POP[k] = np.sort(keys)
    return POP[k]


def detect_salt(hashes, w, split, phase):
    ids = ids_of(w, split, phase).head(300).tolist(); hs = set(hashes)
    for si, s in enumerate(SALT_VALUES):
        if all(hashlib.sha256(f'{s}|{v}'.encode()).hexdigest() in hs for v in ids):
            return si
    return None


def rcl(*args):
    return subprocess.run(RC + list(args), capture_output=True, text=True)


# ---- the archive list
items = []
if a.only in (None, 'recurrent'):
    for l in rcl('lsf', '-R', f'{REMOTE}:{B}/{GROUP_DIRS["recurrent"]}', '--files-only').stdout.splitlines():
        m = re.fullmatch(PAT['recurrent'], l)
        if m:
            items.append(dict(group='recurrent', path=f'{B}/{GROUP_DIRS["recurrent"]}/{l}', window=m[1], pipeline=m[2], model=m[3]))
if a.only in (None, 'mantis_w2'):
    for l in rcl('lsf', f'{REMOTE}:{B}/{GROUP_DIRS["mantis_w2"]}', '--files-only').stdout.splitlines():
        m = re.fullmatch(PAT['mantis_w2'], l)
        if m:
            items.append(dict(group='mantis_w2', path=f'{B}/{GROUP_DIRS["mantis_w2"]}/{l}', window=m[1], pipeline=m[2], model='MANTIS_V2'))
if a.only in (None, 'mantis_v0'):
    for l in rcl('lsf', f'{REMOTE}:{B}/{GROUP_DIRS["mantis_v0"]}', '--files-only').stdout.splitlines():
        m = re.fullmatch(PAT['mantis_v0'], l)
        if m:
            items.append(dict(group='mantis_v0', path=f'{B}/{GROUP_DIRS["mantis_v0"]}/{l}', window=m[1], pipeline='V0', model='MANTIS_V2'))
items.sort(key=lambda x: (x['group'], x['model'], x['window'], int(x['pipeline'][1:])))
if a.limit:
    items = items[:a.limit]
log(f'{len(items)} run archives; salts available: {len(SALT_VALUES)} (values not printed)')

EARLIER = {}
if a.earlier_files_dir:
    for model in ['RNN', 'LSTM', 'GRU', 'BILSTM', 'MANTIS_V2']:
        p = Path(a.earlier_files_dir) / f'CQ_{model}_seed42_qa_files.csv'
        if p.exists():
            for r in pd.read_csv(p, usecols=['window_id', 'pipeline_id', 'eval_split', 'phase_id', 'sha256', 'n_rows']).itertuples():
                EARLIER[(model, r.window_id, r.pipeline_id, r.eval_split, r.phase_id)] = (r.sha256, r.n_rows)

FILES, RUNS = [], []
done = set(); fcsv = OUT / 'qa12_files.csv'; rcsv = OUT / 'qa12_runs.csv'
if fcsv.exists():
    FILES = pd.read_csv(fcsv).to_dict('records'); RUNS = pd.read_csv(rcsv).to_dict('records') if rcsv.exists() else []
    done = {(r['model'], r['window_id'], r['pipeline_id']) for r in RUNS}
    log(f'resume: {len(done)} runs already done')

for it in items:
    if (it['model'], it['window'], it['pipeline']) in done:
        continue
    t0 = time.time(); w, v, model = it['window'], it['pipeline'], it['model']
    p = subprocess.Popen(RC + ['cat', f'{REMOTE}:{it["path"]}'], stdout=subprocess.PIPE)
    manifest, keys, n_ok = None, {}, 0
    rows = []
    try:
        with tarfile.open(fileobj=io.BufferedReader(p.stdout, 1 << 20), mode='r|*') as tf:
            for mem in tf:
                if not mem.isfile() or mem.size == 0:
                    continue
                name = mem.name
                if name.endswith('run_manifest.json'):
                    manifest = json.loads(tf.extractfile(mem).read().decode('utf-8')); continue
                mm = re.search(r'predictions/(validation|test)_(P\d)\.parquet$', name)
                if not mm:
                    continue
                split, ph = mm[1], mm[2]
                data = tf.extractfile(mem).read()
                t = pq.read_table(io.BytesIO(data)); cols = t.schema.names; n = t.num_rows
                P = np.column_stack([t.column(f'prob_{c}').to_numpy(zero_copy_only=False).astype(np.float64) for c in CLASSES])
                h = t.column('enrollment_id_hash').to_pandas()
                hk = np.fromiter((hkey(x) for x in h), dtype=np.int64, count=n)
                yp = t.column('y_pred').to_pandas().astype(str); yt = t.column('y_true').to_pandas().astype(str)
                pidx = yp.map({c: i for i, c in enumerate(CLASSES)}); bad_label = int(pidx.isna().sum()) + int((~yt.isin(CLASSES)).sum()); pi = pidx.fillna(-1).astype(int).to_numpy()
                finite = np.isfinite(P).all(axis=1); sum_err = np.abs(np.where(finite, P.sum(axis=1), np.nan) - 1.0); valid = pi >= 0
                ptrue_pred = np.where(valid, P[np.arange(n), np.where(valid, pi, 0)], np.nan)
                viol_strict = int(((ptrue_pred < P.max(axis=1)) & valid).sum()); mism = int(((P.argmax(axis=1) != pi) & valid).sum())
                row = dict(group=it['group'], model=model, window_id=w, pipeline_id=v, eval_split=split.upper(), phase_id=ph, bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), n_rows=n,
                           qa07_n_nonfinite_prob=int((~finite).sum()), qa07_n_prob_out_of_0_1=int(((P < 0) | (P > 1)).any(axis=1).sum()), qa07_max_abs_sum_err=float(np.nanmax(sum_err)) if finite.any() else None,
                           qa07_n_sum_viol=int((sum_err > TOL).sum()), qa07_n_bad_label=bad_label, qa07_n_argmax_mismatch=mism, qa07_n_pred_below_max=viol_strict, qa07_n_ties=mism - viol_strict,
                           qa12_split_col_ok=bool((t.column('eval_split').to_pandas().astype(str) == split.upper()).all()) if 'eval_split' in cols else None,
                           qa12_synthetic_like_columns=';'.join(c for c in cols if SYN_NAME.search(c)), qa12_n_hash_null=int(h.isna().sum()), qa12_n_hash_duplicate=int(h.duplicated().sum()))
                si = None if a.qa07_only else detect_salt(h.tolist(), w, split.upper(), ph)
                if a.qa07_only:
                    row.update(qa12_pop_checked=None, qa12_pop_size=None, qa12_n_not_in_population=None, qa12_pop_coverage=None)
                elif si is None:
                    row.update(qa12_pop_checked='NO_SALT_MATCH', qa12_pop_size=None, qa12_n_not_in_population=None, qa12_pop_coverage=None)
                else:
                    pop = population(si, w, split.upper(), ph); pos = np.searchsorted(pop, hk); pos[pos >= len(pop)] = 0; inpop = pop[pos] == hk
                    row.update(qa12_pop_checked=True, qa12_pop_size=int(len(pop)), qa12_n_not_in_population=int((~inpop).sum()), qa12_pop_coverage=float(len(np.unique(hk[inpop])) / len(pop)))
                other = keys.pop((ph, 'test' if split == 'validation' else 'validation'), None)
                if other is None:
                    keys[(ph, split)] = hk; row['val_test_key_overlap'] = None
                else:
                    row['val_test_key_overlap'] = int(np.intersect1d(hk, other).size)
                earlier = EARLIER.get((model, w, v, split.upper(), ph))
                row['reference_sha256_available'] = earlier is not None
                row['sha256_equals_reference'] = (earlier[0] == row['sha256']) if earlier else None
                rows.append(row); n_ok += 1
    except Exception as e:
        log(f'ERROR in {it["path"]}: {type(e).__name__}: {e}')
    while p.stdout.read(1 << 20):
        pass
    p.wait()
    exp_v = (manifest or {}).get('validation_rows'); exp_t = (manifest or {}).get('test_rows') or {}
    for r in rows:
        e = exp_v if r['eval_split'] == 'VALIDATION' else (exp_t.get(r['phase_id']) if isinstance(exp_t, dict) else None)
        r['qa12_manifest_rows'] = e; r['qa12_rows_equal_manifest'] = (r['n_rows'] == e) if e is not None else None
    for r in rows:
        r['qa12_rows_equal_population'] = (r['n_rows'] == r['qa12_pop_size']) if r.get('qa12_pop_size') else None
    inp = (manifest or {}).get('input_paths') or {}
    RUNS.append(dict(group=it['group'], model=model, window_id=w, pipeline_id=v, n_pred_files=n_ok, manifest_found=manifest is not None, parent_pipeline=(manifest or {}).get('parent_pipeline'),
                     qa12_eval_inputs_not_train=(all('train' not in Path(inp[k]).parts[-3:-1] and 'balanced' not in inp[k] for k in inp if k != 'train') if inp else None),
                     qa12_train_input_is_balanced=('balanced' in str(inp.get('train'))) if inp else None, tar_sha_note=''))
    FILES.extend(rows)
    pd.DataFrame(FILES).to_csv(fcsv, index=False); pd.DataFrame(RUNS).to_csv(rcsv, index=False)
    log(f'{model} {w} {v} ({it["group"]}): {n_ok}/8 files in {time.time() - t0:.0f}s; total files {len(FILES)}')
    if n_ok != 8:
        log('STOP: a run did not yield 8 prediction files'); sys.exit(3)
log('done')
