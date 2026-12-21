"""Inventory table of the folders delivered by the code team for release r3 (file count, bytes, largest file, scan for learner-level columns and machine paths).
usage: python inventory_r3_folders.py --base WORK_DIR --out OUT_DIR [--drive-root-id ID]   (a Drive root id can also come from the environment variable TEMPO_DRIVE_ROOT_ID)
Local folders are scanned: table files (.parquet, .csv, .tsv) for learner-level column names, text files for machine paths. Drive-only folders are measured with rclone lsjson (no content scan).
Not scanned: archives (.zip .tar .gz .pt) and the content of parquet cells; the three categories the request excludes are not listed (sample-level prediction files, review-only compressed files, notebooks with learner rows)."""
import argparse, csv, json, os, re, subprocess
from pathlib import Path
import pyarrow.parquet as pq
ap = argparse.ArgumentParser(); ap.add_argument('--base', required=True); ap.add_argument('--out', required=True); ap.add_argument('--drive-root-id', default=os.environ.get('TEMPO_DRIVE_ROOT_ID', ''))
args = ap.parse_args(); BASE, OUT = Path(args.base), Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
LEARNER = re.compile(r'(^|_)(enrollment_id|learner_id|user_id|student_id|person_id|username|email)(_hash)?($|_)', re.I)
PATH = re.compile(r'(?<![A-Za-z0-9])[A-Za-z]:[\\/](?!/)|/Users/|/home/[a-z]', re.I)
TEXT = {'.csv', '.tsv', '.json', '.jsonl', '.md', '.txt', '.log', '.py', '.sh', '.yaml', '.yml', '.cff', '.ps1', '.conf'}
ARCH = {'.zip', '.tar', '.gz', '.tgz', '.pt', '.pkl'}
EXCLUDED_DIRS = {'sample_level_predictions'}     # category 1 of the request: sample-level prediction files
LOCAL = [  # (label, path under base, note, contained_in)
 ('release_r3_final_20261218', 'r3_w2_delivery_20261217/release_r3_final_20261218', 'final release folder, accepted 18/12/2026', ''),
 ('release_r3_final_20261218/B8_meta', 'r3_w2_delivery_20261217/release_r3_final_20261218/B8_meta', 'meta-level analysis of the ten runs, negative control, output checks', 'release_r3_final_20261218'),
 ('release_r3_final_20261218/QA17', 'r3_w2_delivery_20261217/release_r3_final_20261218/QA17', 'unit-table check package (QA17)', 'release_r3_final_20261218'),
 ('release_r3_final_20261218/QA', 'r3_w2_delivery_20261217/release_r3_final_20261218/QA', 'check outcomes, evidence, QA07/QA13, reports', 'release_r3_final_20261218'),
 ('release_r3_final_20261218/B_metric_recovery_evidence', 'r3_w2_delivery_20261217/release_r3_final_20261218/B_metric_recovery_evidence', 'accuracy, weighted F1, ROC-AUC recovery evidence', 'release_r3_final_20261218'),
 ('release_r3_candidate_w2rerun_20261217', 'r3_w2_delivery_20261217/package', 'candidate release folder (17/12), superseded by the final folder', ''),
 ('negative_control_r3_dtype_preserved_20261219', 'r3_w2_delivery_20261217/nc_r3_package', 'negative control with dtype-preserving permutation, 115 folds', ''),
 ('negative_control_r3_perm5_20261219', 'r3_w2_delivery_20261217/nc_r3_perm5_package', 'five permutations, 115 folds (exploratory)', ''),
 ('evaluation_slices_r3', 'r3_w2_delivery_20261217/evidence_20261218/evaluation_slices_r3', 'evaluation slice file of the 221 re-run runs and its checks', ''),
 ('R4_regimes_package', 'r4_pack', 'seven regimes, R4 tables and S0 state features', ''),
 ('r3_B_evidence_local_copy', 'r3_deliver', 'evidence and reply documents of the 12/12 candidate (local copy of part of release_r3_candidate_20261212)', ''),
 ('B9_mantis_w2_metric_recovery_20261217', 'b9_mantis_w2_metric_recovery_20261217', 'B9 calibration check of the re-run Mantis cell (package of the other agent)', ''),
 ('review_parallel_checks_20261217', 'review_parallel_checks_delivery_20261217', 'parallel checks package of the other agent', ''),
]
DRIVE = [  # (label, drive path, note)
 ('release_r3_candidate_20261212/r3_B_evidence/' + n, 'cross_task_meta/work_in_progress/release_r3_candidate_20261212/r3_B_evidence/' + n, 'evidence folder of the 12/12 candidate (Drive only)') for n in
 ('B1_runs', 'B3_B4', 'B6_diff_r2_r3', 'B7_QA', 'B9_nhiet_do', 'C_tra_loi_muc3', 'QA07_prediction_files', 'QA11_12_13', 'QA11_tensor_check', 'QA14_sanity', 'QA22_and_S0_group3', 'mantis_V0_rerun')]
def walk(root: Path):
    for p in sorted(root.rglob('*')):
        if p.is_file() and not (EXCLUDED_DIRS & set(p.relative_to(root).parts)): yield p
def scan(root: Path):
    n = total = 0; big = ('', 0); lcols = []; lmention = []; paths = []; arch = 0
    for p in walk(root):
        sz = p.stat().st_size; n += 1; total += sz
        if sz > big[1]: big = (p.relative_to(root).as_posix(), sz)
        ext = p.suffix.lower(); rel = p.relative_to(root).as_posix()
        if ext in ARCH: arch += 1; continue
        try:
            if ext == '.parquet':
                names = pq.ParquetFile(p).schema_arrow.names
                if any(LEARNER.search(c) for c in names): lcols.append(rel)
            elif ext in TEXT:
                with open(p, encoding='utf-8', errors='replace') as f:
                    head = f.readline() if ext in ('.csv', '.tsv') else ''
                    if head and any(LEARNER.search(c.strip('"')) for c in re.split(r'[,\t;]', head)): lcols.append(rel)
                    txt = head + f.read(8_000_000)
                if PATH.search(txt): paths.append(rel)
                if ext not in ('.csv', '.tsv') and re.search(r'\b(enrollment_id|learner_id|user_id)\b', txt): lmention.append(rel)
        except Exception as e:
            lmention.append(f'{rel} (unreadable: {type(e).__name__})')
    return dict(files=n, bytes=total, largest_file=big[0], largest_bytes=big[1], archives_not_scanned=arch, table_files_with_learner_level_columns=len(lcols), machine_path_files=len(paths),
                text_mentions_of_learner_id_names=len(lmention), examples_learner_columns=';'.join(lcols[:5]), examples_machine_path=';'.join(paths[:5]), examples_mentions=';'.join(lmention[:5]))
rows = []
for label, rel, note, cont in LOCAL:
    r = BASE / rel
    if not r.is_dir(): rows.append(dict(folder=label, where='local', note=note + ' (NOT FOUND)', contained_in=cont)); continue
    rows.append(dict(folder=label, where='local', note=note, contained_in=cont, **scan(r)))
for label, path, note in DRIVE:
    if not args.drive_root_id: rows.append(dict(folder=label, where='Drive', note=note + ' (no Drive id given: not measured)', contained_in='')); continue
    out = subprocess.run(['rclone', 'lsjson', '-R', '--files-only', f'gdrive:{path}', '--drive-root-folder-id', args.drive_root_id], capture_output=True, text=True)
    if out.returncode: rows.append(dict(folder=label, where='Drive', note=note + ' (rclone error: not measured)', contained_in='')); continue
    items = [i for i in json.loads(out.stdout) if not (EXCLUDED_DIRS & set(i['Path'].split('/')))]
    big = max(items, key=lambda i: i['Size']) if items else {'Path': '', 'Size': 0}
    rows.append(dict(folder=label, where='Drive', note=note + '; content not scanned', contained_in='', files=len(items), bytes=sum(i['Size'] for i in items), largest_file=big['Path'], largest_bytes=big['Size']))
cols = ['folder', 'where', 'contained_in', 'files', 'bytes', 'largest_file', 'largest_bytes', 'archives_not_scanned', 'table_files_with_learner_level_columns', 'machine_path_files', 'text_mentions_of_learner_id_names', 'examples_learner_columns', 'examples_machine_path', 'examples_mentions', 'note']
with open(OUT / 'inventory_r3_folders.csv', 'w', encoding='utf-8', newline='') as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); [w.writerow(r) for r in rows]
def mb(x): return '' if x in ('', None) else f'{x/2**20:,.1f}'
md = ['| Folder | Where | Files | MiB | Largest file (MiB) | Learner-level columns (files) | Machine paths (files) | Mentions of id names in text (files) | Contained in |', '|---|---|---:|---:|---|---:|---:|---:|---|']
for r in rows: md.append(f"| `{r['folder']}` | {r['where']} | {r.get('files','')} | {mb(r.get('bytes'))} | `{r.get('largest_file','')}` ({mb(r.get('largest_bytes'))}) | {r.get('table_files_with_learner_level_columns','n/a')} | {r.get('machine_path_files','n/a')} | {r.get('text_mentions_of_learner_id_names','n/a')} | {r['contained_in']} |")
(OUT / 'inventory_r3_folders.md').write_text('\n'.join(md) + '\n', encoding='utf-8', newline='\n')
print('\n'.join(md))
