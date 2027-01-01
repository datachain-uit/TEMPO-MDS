"""Build the M-18 seed-44 package (training histories) from the collection pass: one long table (one row per epoch), one per-cell summary, README, scripts, sha256sums.
Same layout as m18_training_history_seed42_20261111. Also writes the runner-commit check (every cell's run_manifest runner_git_commit).
usage: m44_build_m18.py   (inputs $TEMPO_A44_ROOT/m44_collect/*.pkl, outputs $TEMPO_A44_ROOT/m18_44/ and $TEMPO_A44_ROOT/m44_collect/runner_commit_check_seed44.*)"""
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

C = Path('tmp/m44_collect_repair')
OUT = Path('tmp/m18_seed44_repair')
OUT.mkdir(parents=True, exist_ok=True)
hist = pd.read_pickle(C / 'all_histories.pkl')
man = pd.read_pickle(C / 'all_manifests.pkl')
KEY = ['task', 'window_id', 'pipeline_id', 'model_name']
expected = {(task, window, f'V{v}', model) for task in ('CQ', 'LO') for window in ('W1', 'W2', 'W3') for v in range(17) for model in ('RNN','LSTM','GRU','BILSTM','PATCHTST','MANTIS_V2')}
for label, frame in [('history', hist), ('manifest', man)]:
    actual = set(frame[KEY].itertuples(index=False, name=None))
    missing, extra = expected - actual, actual - expected
    if missing or extra:
        raise SystemExit(f'{label}: missing {len(missing)}, extra {len(extra)}; missing examples={sorted(missing)[:20]}')
fcol = 'validation_macro_f1_mean_p1_p4'
rows, long_rows = [], []
for key, g in hist.groupby(KEY, sort=True):
    # one cell can come from more than one archive (e.g. a supplementary bundle): keep the first, report identity
    parts = [x for _, x in g.groupby((g['epoch'].diff() < 0).cumsum())] if 'epoch' in g else [g]
    first = parts[0].reset_index(drop=True)
    same = all(first.drop(columns=[c for c in first.columns if c.endswith('_seconds')], errors='ignore').equals(p.reset_index(drop=True).drop(columns=[c for c in p.columns if c.endswith('_seconds')], errors='ignore')) for p in parts[1:]) if len(parts) > 1 else True
    long_rows.append(first)
    m = man[(man.task == key[0]) & (man.window_id == key[1]) & (man.pipeline_id == key[2]) & (man.model_name == key[3])]
    best_m = m.best_epoch.dropna().iloc[0] if len(m) and m.best_epoch.notna().any() else None
    vce = next((c for c in first.columns if c.startswith('validation_cross_entropy')), None)
    be = int(first.loc[first[fcol].idxmax(), 'epoch']) if fcol in first else None
    rows.append({'task': key[0], 'window_id': key[1], 'pipeline_id': key[2], 'model_name': key[3], 'seed': 44, 'epochs_logged': len(first), 'best_epoch_manifest': best_m,
                 'best_epoch_by_val_macro_f1': be, 'best_epoch_equals_manifest': (int(best_m) == be) if best_m is not None and be is not None else None,
                 'best_validation_macro_f1': float(first[fcol].max()) if fcol in first else None, 'min_validation_ce': float(first[vce].min()) if vce else None,
                 'total_train_seconds': float(first['epoch_seconds'].sum()) if 'epoch_seconds' in first else None, 'n_sources': len(parts), 'sources_identical': same})
allh = pd.concat(long_rows, ignore_index=True)
summ = pd.DataFrame(rows)
allh.to_parquet(OUT / 'm18_training_history_seed44.parquet', index=False)
allh.to_csv(OUT / 'm18_training_history_seed44.csv', index=False, lineterminator='\n')
summ.to_parquet(OUT / 'm18_training_history_cell_summary_seed44.parquet', index=False)
summ.to_csv(OUT / 'm18_training_history_cell_summary_seed44.csv', index=False, lineterminator='\n')
cells = summ.groupby(['task', 'model_name']).size().to_dict()
print('cells per task/model', cells)
print('total cells', len(summ), 'epoch rows', len(allh))
bad = {k: v for k, v in cells.items() if v != 51}
(OUT / 'README.md').write_text(
    f"# M-18 — training history of seed 44 (F1, F2, F3; CQ and LO)\n\nScope: 12 families × 51 cells (3 windows × 17 pipelines V0–V16) = {len(summ)} cells, {len(allh):,} epoch rows.\n"
    "Model families: RNN, LSTM, GRU, BILSTM (F1), PATCHTST (F2), MANTIS_V2 (F3), for the two tasks CQ and LO. Seed 44.\n\nFiles:\n"
    "- `m18_training_history_seed44.parquet|csv`: one row per epoch (task, window_id, pipeline_id, model_name, seed, epoch and the loss, validation F1 and time columns).\n"
    "- `m18_training_history_cell_summary_seed44.parquet|csv`: one row per cell (number of epochs, best epoch according to the manifest and according to validation F1, best validation F1, total train seconds).\n"
    "- `m44_stream.py`, `m44_build_m18.py`: the scripts that build the package (they read the original `train_history.parquet` in each result file on Drive, and the `history` of `f3_cell_record.json` for Mantis; nothing is recomputed).\n"
    "- `sha256sums.txt`.\n\n"
    "Source notes: F1 from `f1_recurrent_seed44_20261115`; PatchTST from `patchtst_seed44_cells_20261116` (CQ) and `patchtst_seed44_20261117` (LO); Mantis from `mantis_v2_seed44_exploratory_20261116` (CQ) and `..._20261118` (LO). "
    "The columns `n_sources` and `sources_identical` show which cells have more than one source on Drive and whether those sources are identical.\n"
    + (f"\nScope note: the combinations that do not have all 51 cells: {bad}\n" if bad else ''), encoding='utf-8', newline='\n')
for f in ('m44_stream_repair.py', 'm44_build_m18_repair.py'):
    shutil.copy2(Path('tmp') / f, OUT / f)
lines = []
for p in sorted(x for x in OUT.iterdir() if x.name != 'sha256sums.txt'):
    lines.append(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n')
(OUT / 'sha256sums.txt').write_text(''.join(lines), encoding='utf-8', newline='\n')
# runner commit check (item 4)
conflicts = man.groupby(KEY, dropna=False)['runner_git_commit'].nunique(dropna=False)
if (conflicts > 1).any():
    raise SystemExit(f'Conflicting runner commits: {conflicts[conflicts > 1].to_dict()}')
chk = man.drop_duplicates(subset=KEY).copy()
chk['runner_git_commit'] = chk['runner_git_commit'].fillna('NULL')
cnt = chk.groupby(['task', 'model_name', 'runner_git_commit']).size().rename('cells').reset_index()
cnt.to_csv(C / 'runner_commit_check_seed44.csv', index=False, lineterminator='\n')
chk.drop(columns=['archive']).to_csv(C / 'runner_commit_check_seed44_cells.csv', index=False, lineterminator='\n')
print(cnt.to_string())
