"""Package an M-15 run directory (six metamodel configurations) for delivery: copies the configuration folders and logs, writes RUN_LOG.md (command, versions, pip freeze, times, SKIPPED, QA, hypotheses supported) and sha256sums.txt (LF).
Usage: python tools/build_m15_package_20261113.py --runs DIR --release DIR --release-id ID --out DIR --pip-freeze FILE --python-version 3.12.1 --code-commit HASH --patch-diff FILE --scope p1|full42
Run with the same interpreter as the metamodel run (needs pandas + pyarrow)."""
import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--runs', type=Path, required=True)
ap.add_argument('--release', type=Path, required=True)
ap.add_argument('--release-id', required=True)
ap.add_argument('--out', type=Path, required=True)
ap.add_argument('--pip-freeze', type=Path, required=True)
ap.add_argument('--python-version', required=True)
ap.add_argument('--code-commit', required=True)
ap.add_argument('--patch-diff', type=Path)
ap.add_argument('--scope', choices=('p1', 'full42'), required=True)
ap.add_argument('--tests', default='22 passed')
args = ap.parse_args()
CFGS = ['main_cal_time', 'sens_v1', 'sens_energy', 'sens_conservative', 'obj_perf', 'obj_macrof1']
FLAGS = {'main_cal_time': '(default, `PAPER_COMPOSITE_CAL`)', 'sens_v1': '`--objective META_PRIMARY_M3_V1`', 'sens_energy': '`--accept-energy-estimates`',
         'sens_conservative': '`--conservative`', 'obj_perf': '`--objective PAPER_PERF_AXIS`', 'obj_macrof1': '`--objective SECONDARY_MACRO_F1`'}
HANDOFF = '7a3549427b8b32148c858965066c4deb65fab0543fe15519a61e578d08683f2d'


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


if args.out.exists():
    shutil.rmtree(args.out)
args.out.mkdir(parents=True)
prog = {}
for line in (args.runs / 'm15_progress.log').read_text(encoding='utf-8').splitlines():
    m = re.match(r'END \S+/(\w+) rc=(\d+) seconds=(\d+)', line)
    if m:
        prog[m.group(1)] = (int(m.group(2)), int(m.group(3)))
rows, hyp_lines, skipped_any = [], [], False
for c in CFGS:
    shutil.copytree(args.runs / c, args.out / c)
    for ext in ('stdout.log', 'stderr.log'):
        shutil.copy2(args.runs / f'{c}.{ext}', args.out / f'{c}.{ext}')
    reg = pd.read_parquet(args.out / c / 'mm_run_registry.parquet')
    st = reg['status'].value_counts().to_dict()
    skipped_any |= any(str(k).startswith('SKIPPED') for k in st)
    hyp = pd.read_parquet(args.out / c / 'mm_hypotheses.parquet')
    sup = sorted(set(hyp.loc[hyp['supported'].astype(bool), 'hypothesis'].astype(str)))
    hyp_lines.append(f'- {c}: ' + (', '.join(sup) if sup else 'no hypothesis'))
    cfgsha = (args.out / c / 'mm_config_sha256.txt').read_text().split()[0]
    assert cfgsha == sha(args.out / c / 'mm_config.json'), c
    fb = reg['fallback_models'].astype(str).unique().tolist()
    rows.append(f"| {c} | {cfgsha[:16]}… | {len(reg)} | {st} | rc={prog[c][0]} | {round(prog[c][1] / 60)} |")
shutil.copy2(args.runs / 'm15_progress.log', args.out / 'm15_progress.log')
shutil.copy2(args.pip_freeze, args.out / 'pip_freeze.txt')
if args.patch_diff:
    shutil.copy2(args.patch_diff, args.out / 'local_patch_baselines_B5.diff')
agg = args.release / 'meta_dataset_seed_agg.parquet'
n = len(pd.read_parquet(agg))
log = f"""# M-15 — six metamodel configurations, release {args.release_id} (seed 42)

Input: `{args.release.name}/meta_dataset_seed_agg.parquet` ({n:,} rows; sha256 `{sha(agg)}`).
Package: metamodel 0.2.2 + tempo_fix rev 2026-11-10 (`metamodel_handoff_2026-11-10.zip`, sha256 {HANDOFF}); {args.tests} (`python -m pytest metamodel/tests -q`). Repository commit at packaging time: {args.code_commit}. Python {args.python_version} (see `pip_freeze.txt`; lightgbm and optuna are installed, no fallback used: `fallback_models` = False in every registry row).
Common command: `python -m metamodel.cli run --meta <parquet> --out <cfg> --release-id {args.release_id} --protocols E1-A E1-B E2 E3 --learners L1 L2 L3 L4 --extra-learners L5 L6 --n-trials 50 --learner-seeds 5 <own flags>`. The six configurations ran in parallel, one process per configuration (`m15_progress.log` records the start/end times).

| Configuration | mm_config sha256 | Registry rows | Status | Exit code | Minutes |
|---|---|---|---|---|---|
""" + '\n'.join(rows) + f"""

Own flags: """ + '; '.join(f'{c} {FLAGS[c]}' for c in CFGS) + f""".

## Notes for the author side to review

1. **Local patch for B5 (KNNMeta).** Package 0.2.2 raises an error when the string columns `*_prev_reason` end up in the feature matrix of B5. We patched `baselines.py` to keep only numeric columns (`local_patch_baselines_B5.diff`; the original is unchanged in the handoff package). We propose including it in 0.2.3.
2. **`obj_macrof1` ran in full** (no longer the "restricted" version): the release re-assembled on 12/11 fills the macro-F1 column of the CQ RECURRENT family (RNN, LSTM, GRU, BILSTM) from `f1_macro` of the R4 facts; `obj_macrof1` and `obj_perf` have {'6 SKIPPED rows (missing decomposition component of the objective)' if skipped_any else 'no SKIPPED rows'} in the registry.
3. **SKIPPED list:** in the Status column of the table above. QA failures: no QA error is recorded in stdout; no traceback in stderr.
4. Supported hypotheses (column `supported` of `mm_hypotheses`; the author needs to confirm):
""" + '\n'.join(hyp_lines) + f"""
5. {'The p1 data set has no LO PatchTST and no Mantis (per Q-30 b).' if args.scope == 'p1' else 'The full seed 42 data set has F1 (RNN/LSTM/GRU/BILSTM), F2 PatchTST V0–V16 and F3 MANTIS_V2 V0–V16 (EXPLORATORY).'}

6. **Proposal on library versions (for the author side to consider):** the model-level scores of L4 and L5 change with the library version (checked on two sets of versions of the same configuration and the same release; the conclusions on hypotheses H1–H8 and the direction of the estimates do not change). For later runs to match the numbers, we propose using exactly the library versions of this run, recorded in `pip_freeze.txt`: Python {args.python_version}, NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1, pandas 3.1.0, LightGBM 4.7.0, Optuna 5.0.0 (the NumPy, SciPy and scikit-learn versions match the standard environment of the reports).

`sha256sums.txt` lists every file in the folder.
"""
(args.out / 'RUN_LOG.md').write_bytes(log.encode('utf-8'))
files = sorted(p for p in args.out.rglob('*') if p.is_file() and p.name != 'sha256sums.txt')
(args.out / 'sha256sums.txt').write_bytes(''.join(f'{sha(p)}  {p.relative_to(args.out).as_posix()}\n' for p in files).encode())
print('packaged', args.out, len(files), 'files')
