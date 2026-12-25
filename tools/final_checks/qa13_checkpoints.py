"""Checkpoint-level check of one checkpoint and one preprocessing per run, on the stored run archives or run folders (read only, streamed, nothing is stored).
Input: a read list (csv with columns task, model_name, seed, window_id, pipeline_id, package_kind, package_path, recorded_sha256); the path is relative to the remote given by TEMPO_STORE_REMOTE.
  recurrent / PatchTST runs (model.pt):
     C1 sha256 of the checkpoint equals the recorded sha256;
     C2 the layout embedded in the checkpoint equals feature_layout.json of the run;
     C3 best_epoch in the checkpoint equals the epoch selected from train_history.parquet by the runner's rule (max of validation macro-F1 mean P1-P4, then -validation cross-entropy mean P1-P4);
     C4 best_epoch in the checkpoint equals best_epoch of run_manifest.json; C7 the sha256 of feature_layout.json equals the one recorded in the manifest;
  MantisV2 runs (probe_head.pt):
     C1 as above; C3 best_epoch in the checkpoint equals best_epoch of f3_cell_record.json; model revision, adapter digest and epoch counts equal the record and the manifest;
     saved probabilities (when stored) give the stored predictions by argmax; spec digest, encoder digest and backbone pin are compared across the runs of a unit by the caller.
usage: python qa13_checkpoints.py OUT_DIR READ_LIST.csv [N_LIMIT]
env: TEMPO_STORE_CMD (command prefix of the remote-store client, including the root of the store; never printed), TEMPO_STORE_REMOTE (name of the remote), QA13_WORKERS, QA13_MIN_FREE_GB"""
import ctypes, hashlib, io, json, os, re, subprocess, sys, tarfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, torch

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
READ = pd.read_csv(sys.argv[2]); LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else None
import shlex
RC = shlex.split(os.environ['TEMPO_STORE_CMD']); REMOTE = os.environ['TEMPO_STORE_REMOTE']
WORKERS = int(os.environ.get('QA13_WORKERS', '3')); MIN_FREE_GB = float(os.environ.get('QA13_MIN_FREE_GB', '4.0'))
DONE_FILE = OUT / 'qa13_checkpoint_runs.csv'
CLS = {'c0': 0, 'c1': 1, 'c2': 2}


def free_gb():
    class MS(ctypes.Structure):
        _fields_ = [('l', ctypes.c_ulong), ('m', ctypes.c_ulong), ('tp', ctypes.c_ulonglong), ('ap', ctypes.c_ulonglong), ('tpf', ctypes.c_ulonglong), ('apf', ctypes.c_ulonglong), ('tv', ctypes.c_ulonglong), ('av', ctypes.c_ulonglong), ('e', ctypes.c_ulonglong)]
    s = MS(); s.l = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)); return s.ap / 2**30


def wait_mem():
    while free_gb() < MIN_FREE_GB: time.sleep(20)


def sha(b): return hashlib.sha256(b).hexdigest()


def sha(b): return hashlib.sha256(b).hexdigest()




PAT_REC = re.compile(r'(?:^|/)(?:(CQ|LO)/)?(W\d)/(V\d+)/([A-Z0-9_]+)/seed=(\d+)/([^/]+)$')
PAT_MAN = re.compile(r'(?:^|/)runs/(W\d)/(V\d+)/(result/probe_head\.pt|result/f3_cell_record\.json|result/validation_probabilities\.npy|result/test_probabilities\.npy|run_manifest\.json|predictions/[a-z]+_P\d\.parquet)$')
KEEP_REC = {'model.pt', 'train_history.parquet', 'feature_layout.json', 'run_manifest.json'}


def stream_archive(path, want, stop_when):
    """stream an archive from the remote store; call want(name)->bool to decide which members to read; stop_when(got)->bool"""
    p = subprocess.Popen(RC + ['cat', f'{REMOTE}:{path}'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL); got = {}
    try:
        with tarfile.open(fileobj=p.stdout, mode='r|*') as t:
            for m in t:
                if m.isfile() and want(m.name):
                    got[m.name] = t.extractfile(m).read()
                    if stop_when(got): break
    finally:
        p.kill(); p.wait()
    return got


def select_epoch(h):
    key = list(zip(h['validation_macro_f1_mean_p1_p4'], -h['validation_cross_entropy_mean_p1_p4']))
    return int(h['epoch'].iloc[max(range(len(key)), key=lambda i: key[i])])


def check_recurrent(task, model, seed, W, V, files, rec_hash):
    r = dict(task=task, model_name=model, seed=seed, window_id=W, pipeline_id=V, family='checkpoint', checkpoint_file='model.pt')
    if 'model.pt' not in files or 'feature_layout.json' not in files or 'train_history.parquet' not in files:
        r.update(verdict='MISSING_MEMBER', missing=';'.join(sorted(KEEP_REC - set(files)))); return r
    ck = torch.load(io.BytesIO(files['model.pt']), map_location='cpu', weights_only=False); lay = json.loads(files['feature_layout.json'])
    h = pd.read_parquet(io.BytesIO(files['train_history.parquet'])); sel = select_epoch(h)
    man = json.loads(files['run_manifest.json']) if 'run_manifest.json' in files else {}
    r['checkpoint_sha256'] = sha(files['model.pt']); r['recorded_sha256'] = rec_hash
    r['C1_sha_equals_recorded'] = (r['checkpoint_sha256'] == rec_hash) if isinstance(rec_hash, str) else None
    r['best_epoch_in_checkpoint'] = int(ck['best_epoch']); r['epoch_from_history'] = sel; r['n_epochs_in_history'] = len(h)
    r['C2_layout_in_checkpoint_equals_file'] = bool(ck['layout'] == lay)
    r['C3_best_epoch_equals_history_rule'] = r['best_epoch_in_checkpoint'] == sel
    be = man.get('best_epoch'); r['best_epoch_in_manifest'] = be
    r['C4_best_epoch_equals_manifest'] = (int(be) == r['best_epoch_in_checkpoint']) if be is not None else None
    r['feature_layout_sha256'] = 'sha256:' + sha(files['feature_layout.json'])
    r['manifest_layout_sha256'] = man.get('feature_layout_sha256')
    r['C7_layout_sha_equals_manifest'] = (r['feature_layout_sha256'] == man.get('feature_layout_sha256')) if man.get('feature_layout_sha256') else None
    ok = r['C2_layout_in_checkpoint_equals_file'] and r['C3_best_epoch_equals_history_rule'] and r['C1_sha_equals_recorded'] is not False and r['C4_best_epoch_equals_manifest'] is not False and r['C7_layout_sha_equals_manifest'] is not False
    r['verdict'] = 'OK' if ok else 'MISMATCH'; return r


def check_mantis(task, model, seed, W, V, files, rec_hash):
    r = dict(task=task, model_name=model, seed=seed, window_id=W, pipeline_id=V, family='mantis_probe', checkpoint_file='probe_head.pt')
    need = ['result/probe_head.pt', 'result/f3_cell_record.json', 'run_manifest.json']
    if any(k not in files for k in need):
        r.update(verdict='MISSING_MEMBER', missing=';'.join(k for k in need if k not in files)); return r
    ck = torch.load(io.BytesIO(files['result/probe_head.pt']), map_location='cpu', weights_only=False); cr = json.loads(files['result/f3_cell_record.json']); man = json.loads(files['run_manifest.json'])
    r['checkpoint_sha256'] = sha(files['result/probe_head.pt']); r['recorded_sha256'] = rec_hash; r['C1_sha_equals_recorded'] = (r['checkpoint_sha256'] == rec_hash) if isinstance(rec_hash, str) else None
    h = cr['history']; r['best_epoch_in_checkpoint'] = int(ck['best_epoch']); r['best_epoch_in_record'] = int(cr['best_epoch']); r['C3_best_epoch_equals_record'] = r['best_epoch_in_checkpoint'] == r['best_epoch_in_record']
    r['model_revision_equal'] = ck.get('model_revision') == cr.get('model_revision')
    ad = cr.get('adapter'); r['adapter_digest_equal'] = (ck.get('adapter_digest') == ad.get('digest')) if isinstance(ad, dict) and 'digest' in ad else None
    r['epochs_equal'] = len(h) == cr.get('epochs_trained') == man.get('epochs_trained', (man.get('mantis_native') or {}).get('epochs_trained'))
    r['spec_digest'] = cr.get('spec_digest'); r['encoder_digest'] = cr.get('encoder_digest'); r['backbone_pin_sha256'] = sha(json.dumps(cr.get('backbone_pin'), sort_keys=True).encode())
    # saved probabilities versus the stored prediction files
    pred_ok = None; md = None
    names = [k for k in files if k.startswith('predictions/')]
    if names and 'result/validation_probabilities.npy' in files and 'result/test_probabilities.npy' in files:
        pred_ok = True; md = 0.0
        for s_, key in (('validation', 'result/validation_probabilities.npy'), ('test', 'result/test_probabilities.npy')):
            arr = np.load(io.BytesIO(files[key]))
            for k in range(4):
                fn = f'predictions/{s_}_P{k+1}.parquet'
                if fn not in files: pred_ok = None; continue
                pp = pd.read_parquet(io.BytesIO(files[fn])); Pk = pp[['prob_c0', 'prob_c1', 'prob_c2']].to_numpy(float)
                md = max(md, float(np.abs(arr[:, k, :].astype(float) - Pk).max()))
                pred_ok = pred_ok and bool(len(arr) == len(pp) and (arr[:, k, :].argmax(1) == pp.y_pred.map(CLS).to_numpy()).all())
    r['saved_probabilities_argmax_equals_predictions'] = pred_ok; r['saved_vs_prediction_prob_max_abs_diff'] = md
    ok = r['C3_best_epoch_equals_record'] and r['model_revision_equal'] and r['epochs_equal'] and r['C1_sha_equals_recorded'] is not False and r['adapter_digest_equal'] is not False and pred_ok is not False
    r['verdict'] = 'OK' if ok else 'MISMATCH'; return r


REC = {(r.task, r.model_name, r.seed, r.window_id, r.pipeline_id): r.recorded_sha256 for r in READ.itertuples()}


def recorded(task, model, seed, W, V): return REC.get((task, model, seed, W, V))


lock = threading.Lock(); results = []


def flush():
    with lock:
        if results:
            df = pd.DataFrame(results)
            if DONE_FILE.exists(): df = pd.concat([pd.read_csv(DONE_FILE), df], ignore_index=True)
            df.to_csv(DONE_FILE, index=False); results.clear()


def process_package(item):
    kind, path, keys, task, seed = item
    wait_mem(); out = []
    try:
        if kind == 'archive':
            first = keys[0]; is_man = first[1] == 'MANTIS_V2'
            want_keys = {(k[3], k[4]) for k in keys}   # (window, pipeline)
            if is_man:
                def want(n):
                    m = PAT_MAN.search(n); return bool(m) and (m.group(1), m.group(2)) in want_keys
                def stop(got):
                    return all(all(f'{w}/{v}/{x}' in {g.split('runs/')[-1] for g in got} for x in ('result/probe_head.pt', 'result/f3_cell_record.json', 'run_manifest.json', 'predictions/test_P4.parquet')) for w, v in want_keys)
                got = stream_archive(path, want, stop)
                for k in keys:
                    pre = f'runs/{k[3]}/{k[4]}/'
                    files = {n.split(pre)[-1]: v for n, v in got.items() if pre in n}
                    out.append(check_mantis(k[0], k[1], k[2], k[3], k[4], files, recorded(*k)))
            else:
                def want(n):
                    m = PAT_REC.search(n); return bool(m) and m.group(6) in KEEP_REC and (m.group(2), m.group(3)) in want_keys
                need = len(want_keys) * 4
                def stop(got): return len(got) >= need and all(any(n.endswith(f'/{w}/{v}/{keys[0][1]}/seed={keys[0][2]}/{f}') for n in got) for w, v in want_keys for f in ('model.pt', 'train_history.parquet', 'feature_layout.json', 'run_manifest.json'))
                got = stream_archive(path, want, stop)
                for k in keys:
                    tail = f'/{k[3]}/{k[4]}/{k[1]}/seed={k[2]}/'
                    files = {n.rsplit('/', 1)[-1]: v for n, v in got.items() if tail in '/' + n}
                    out.append(check_recurrent(k[0], k[1], k[2], k[3], k[4], files, recorded(*k)))
        else:   # loose run directory: files copied one by one
            for k in keys:
                base = path
                files = {}
                if k[1] == 'MANTIS_V2':   # standardized loose layout
                    names = {'probe_head.pt': 'result/probe_head.pt', 'mantis_native/f3_cell_record.json': 'result/f3_cell_record.json', 'run_manifest.json': 'run_manifest.json'}
                else:
                    names = {n_: n_ for n_ in ('model.pt', 'train_history.parquet', 'feature_layout.json', 'run_manifest.json')}
                for src_, dst_ in names.items():
                    p = subprocess.run(RC + ['cat', f'{REMOTE}:{base}/{src_}'], capture_output=True)
                    if p.returncode == 0 and len(p.stdout): files[dst_] = p.stdout
                out.append((check_mantis if k[1] == 'MANTIS_V2' else check_recurrent)(k[0], k[1], k[2], k[3], k[4], files, recorded(*k)))
    except Exception as e:
        for k in keys: out.append(dict(task=k[0], model_name=k[1], seed=k[2], window_id=k[3], pipeline_id=k[4], verdict='ERROR', error=str(e)[:160]))
    with lock: results.extend(out)
    return len(out)



done = set()
if DONE_FILE.exists():
    d0 = pd.read_csv(DONE_FILE); done = set(zip(d0.task, d0.model_name, d0.seed, d0.window_id, d0.pipeline_id))
READ = READ[[k not in done for k in zip(READ.task, READ.model_name, READ.seed, READ.window_id, READ.pipeline_id)]]
if LIMIT: READ = READ.head(LIMIT)
print('runs to read', len(READ), flush=True)
merged = {}
for r in READ.itertuples():
    key = (r.task, r.model_name, r.seed, r.window_id, r.pipeline_id)
    if r.package_kind == 'archive': merged.setdefault(('archive', r.package_path, r.task, r.seed), []).append(key)
    else: merged[('loose', r.package_path + '#' + '|'.join(map(str, key)), r.task, r.seed)] = [key]
work = [(kind, path.split('#')[0], keys, task, seed) for (kind, path, task, seed), keys in merged.items()]
print('packages', len(work), flush=True)
t0 = time.time(); n = 0
with ThreadPoolExecutor(max_workers=WORKERS) as pool:
    futs = [pool.submit(process_package, w) for w in work]
    for i, f in enumerate(futs):
        n += f.result()
        if (i + 1) % 10 == 0:
            flush(); print(f'{i + 1}/{len(work)} packages, {n} runs, {round(time.time() - t0)} s, free RAM {free_gb():.1f} GB', flush=True)
flush(); print('DONE', n, round(time.time() - t0), flush=True)
