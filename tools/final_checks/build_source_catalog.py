# -*- coding: utf-8 -*-
"""Source catalogue of the prediction files of the 36 units, rebuilt from (a) the Drive listing of each seed folder and (b) the per-file tables of the earlier check
(unit, window, pipeline, split, phase, source: archive name or loose file name). One row per file, in the format read by qa_pred_audit.py (pred_files_unified.parquet).
The source is chosen with the ranking of qa_pred_audit.py (preferred packages first, pilots/replays/ablations last). Whether the chosen file is the file of the earlier table is checked
afterwards by comparing sha256.
usage: python build_source_catalog.py --listing DIR --tables DIR --out FILE [--skip-units U1,U2] [--w2-skip]"""
import argparse, re
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument('--listing', required=True); ap.add_argument('--tables', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--skip-units', default=''); ap.add_argument('--skip-cells', default='')   # skip-cells: 'UNIT:W2' list
a = ap.parse_args()
PREFER = ['primary/release=LO_STATIC_V2', 'primary/family=PATCHTST', 'cq_recurrent_batch2048_seed42', 'cq_lstm_batch2048_full', 'cq_rnn_historical_layout_batch2048', 'mantis_v2_seed', 'staging_incoming']
DENY = ['pilot', 'determinism', 'replay', 'ablation', '/vastai/', 'vastai_runs', 'matched_historical', 'baseline_drive', 'nvml_historical', 'cohort_audit', 'host_backups']


def rank(p):
    if any(d in p for d in DENY): return 2
    return 0 if any(x in p for x in PREFER) else 1


skip_units = set(x for x in a.skip_units.split(',') if x); skip_cells = set(tuple(x.split(':')) for x in a.skip_cells.split(',') if x)
L = {}
for t in ('CQ', 'LO'):
    for s in (42, 43, 44):
        L[(t, s)] = [l.strip() for l in open(f'{a.listing}/{t}_{s}.txt', encoding='utf-8') if l.strip()]
rows, missing = [], []
for f in sorted(Path(a.tables).glob('*_qa_files.csv')) + sorted(Path(a.tables).glob('*_qa_fill_files.csv')):
    d = pd.read_csv(f)
    unit = d.unit.iloc[0]
    if unit in skip_units: continue
    task, rest = unit.split('_', 1); model, seed = rest.rsplit('_seed', 1); seed = int(seed)
    lst = L[(task, seed)]
    by_base = {}
    for p in lst: by_base.setdefault(p.rsplit('/', 1)[-1], []).append(p)
    for r in d.itertuples():
        if (unit, r.window_id) in skip_cells: continue
        split = r.eval_split.lower()
        if '.tar' in r.source:
            cand = by_base.get(r.source, []); kind = 'tar'
        else:
            kind = 'loose'
            pat = re.compile(rf'(?:^|/){r.window_id}/{r.pipeline_id}/(?:.*/)?predictions/{split}_{r.phase_id}\.parquet$')
            cand = [p for p in lst if pat.search(p) and (model in p.split('/') or f'/{model.lower()}_' in p or f'/{model.lower()}/' in p or model == 'MANTIS_V2' and 'MANTIS_V2' in p or model == 'PATCHTST' and 'PATCHTST' in p)]
            if model in ('RNN', 'LSTM', 'GRU', 'BILSTM'):
                cand = [p for p in cand if re.search(rf'(?:/{model}/|/{model.lower()}/|/{model.lower()}_seed|models/{model}/|/{model.lower()}$)', p) or f'{model.lower()}_seed' in p]
        if not cand:
            missing.append((unit, r.window_id, r.pipeline_id, r.eval_split, r.phase_id, r.source)); continue
        best = sorted(cand, key=lambda p: (rank(p), p))[0]
        rows.append(dict(task=task, model_name=model, seed=seed, window_id=r.window_id, pipeline_id=r.pipeline_id, split=r.eval_split, phase_id=r.phase_id, kind=kind, path=best, n_candidates=len(cand)))
cat = pd.DataFrame(rows); cat.to_parquet(a.out, index=False)
print('rows', len(cat), 'units', cat.groupby(['task', 'model_name', 'seed']).ngroups, 'missing', len(missing), 'multi-candidate rows', int((cat.n_candidates > 1).sum()))
pd.DataFrame(missing, columns=['unit', 'window_id', 'pipeline_id', 'split', 'phase_id', 'source']).to_csv(str(a.out) + '.missing.csv', index=False)
