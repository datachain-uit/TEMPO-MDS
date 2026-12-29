"""Build the two part archives of the meta-dataset (meta_dataset_CQ.zip, meta_dataset_LO.zip) from the folder of the two complete tables.
Rows are selected by the column `task`; no value is recomputed. Copied files are copied byte for byte.
usage: python build_meta_dataset_split.py --final FINAL_DIR --stats STATS_DIR --out OUT_DIR [--qa-source QA/qa_outcomes.csv]
FINAL_DIR: folder of the meta-dataset (two tables, column dictionary, manifest, QA/qa_outcomes.csv, SHA256SUMS.txt)
STATS_DIR: folder with the four column_statistics_*.csv of column_statistics_by_part.zip
OUT_DIR  : receives the two zip files and the staging folders (stage_<TASK>/)"""
import argparse, hashlib, json, shutil, sys, zipfile
from pathlib import Path
import pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq

ap = argparse.ArgumentParser(); ap.add_argument('--final', required=True); ap.add_argument('--stats', required=True); ap.add_argument('--out', required=True); ap.add_argument('--qa-source', default='QA/qa_outcomes.csv')
args = ap.parse_args(); FINAL, STATS, OUT = Path(args.final), Path(args.stats), Path(args.out)
RELEASE = json.loads((FINAL / 'meta_release_manifest.json').read_text(encoding='utf-8'))['meta_release_id']
DOI_S, DOI_D = '10.5281/zenodo.25481356', '10.5281/zenodo.25480978'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
SRC = {'seed_level': FINAL / 'meta_dataset_seed_level.parquet', 'seed_agg': FINAL / 'meta_dataset_seed_agg.parquet'}
DESC = {'CQ': 'early course-quality prediction', 'LO': 'early learning-outcome prediction'}
FIXED = (1980, 1, 1, 0, 0, 0)

def write_zip(folder: Path, zip_path: Path, root: str):
    files = sorted((p for p in folder.rglob('*') if p.is_file()), key=lambda p: p.relative_to(folder).as_posix())   # plain string order: the same on every operating system
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in files:
            zi = zipfile.ZipInfo(f'{root}/{p.relative_to(folder).as_posix()}', FIXED); zi.compress_type = zipfile.ZIP_DEFLATED; zi.external_attr = 0o644 << 16
            z.writestr(zi, p.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)

tables = {k: pq.read_table(v) for k, v in SRC.items()}
src_sha = {k: sha(v) for k, v in SRC.items()}
OUT.mkdir(parents=True, exist_ok=True)
for task in ('CQ', 'LO'):
    root = f'meta_dataset_{task}'; stage = OUT / f'stage_{task}' / root
    if stage.parent.exists(): shutil.rmtree(stage.parent)
    stage.mkdir(parents=True)
    info = {}
    for k, t in tables.items():
        part = t.filter(pc.equal(t['task'], pa.scalar(task, t.schema.field('task').type)))
        name = f'meta_dataset_{k}_{task}.parquet'
        pq.write_table(part, stage / name, compression='snappy', version='2.6')
        info[k] = {'file': name, 'rows': part.num_rows, 'columns': part.num_columns, 'source_rows': t.num_rows, 'source_columns': t.num_columns}
    for name, src in (('meta_column_dictionary.csv', FINAL / 'meta_column_dictionary.csv'), ('meta_release_manifest.json', FINAL / 'meta_release_manifest.json'), ('qa_outcomes.csv', FINAL / args.qa_source)):
        shutil.copyfile(src, stage / name)
    for k in ('seed_level', 'seed_agg'):
        shutil.copyfile(STATS / f'column_statistics_{k}_{task}.csv', stage / f'column_statistics_{k}_{task}.csv')
    readme = f'''# TEMPO-MDS meta-dataset: part {task} ({DESC[task]})

This archive is one of the two parts of the meta-dataset (data release `{RELEASE}`). It holds every row of the two tables of the release whose column `task` is `{task}`.
The rows were selected only by that column: no value was recomputed, the column order and the column types are those of the release tables.

| File | Content |
|---|---|
| `meta_dataset_seed_level_{task}.parquet` | seed-level table, {info['seed_level']['rows']:,} rows, {info['seed_level']['columns']} columns (source table: {info['seed_level']['source_rows']:,} rows) |
| `meta_dataset_seed_agg_{task}.parquet` | seed-aggregated table, {info['seed_agg']['rows']:,} rows, {info['seed_agg']['columns']:,} columns (source table: {info['seed_agg']['source_rows']:,} rows) |
| `meta_column_dictionary.csv` | column dictionary of the release (block, role, type, nullability, unit, value domain), byte for byte as in the release |
| `meta_release_manifest.json` | manifest of the release, byte for byte as in the release |
| `qa_outcomes.csv` | outcomes of the 24 checks of the release (QA01 to QA24), byte for byte as in the release |
| `column_statistics_seed_level_{task}.csv`, `column_statistics_seed_agg_{task}.csv` | per-column statistics of the two tables of this part ({info['seed_level']['columns']} and {info['seed_agg']['columns']:,} rows) |
| `PART_MANIFEST.json` | release id, task, selection rule, sha256 of the two source tables, rows and columns of the two parts, sha256 of every other file of the archive except `SHA256SUMS.txt`, version of the parquet writer |
| `SHA256SUMS.txt` | sha256 of every file of the archive except itself |

## Reading and joining the two parts
Read the parquet files with any Arrow-based reader (for example `pyarrow` or `pandas`). To rebuild the two tables of the release, concatenate the table of this part with the same table of the other part (`meta_dataset_CQ` and `meta_dataset_LO`):
seed-level table = rows of CQ + rows of LO (73,440 rows, 561 columns); seed-aggregated table = rows of CQ + rows of LO (24,480 rows, 1,797 columns). Sorting the seed-level table by `meta_obs_id`, and the seed-aggregated table by `task`, `window_id`, `pipeline_id`, `model_name`, `eval_split`, `phase_id`, `subgroup_axis`, `subgroup_value` (plus the other key columns of the dictionary), gives the tables of the release cell by cell.
The two tables of per-column statistics describe the released tables on the rows of this part. They add no experimental result and hold no record of a learner.

## Where to go next
- Data record (this archive belongs to it): https://doi.org/{DOI_D}. Its `README_DATA.md` describes the whole meta-dataset, the files of the record and the data licence (`DATA-LICENSE.md`, `GPL-3.0.txt`).
- Code record: https://doi.org/{DOI_S}.
- Both DOIs are version DOIs and resolve once the records are published.
'''
    (stage / 'README.md').write_text(readme, encoding='utf-8', newline='\n')
    files = {p.name: sha(p) for p in sorted(stage.iterdir()) if p.name not in ('PART_MANIFEST.json', 'SHA256SUMS.txt')}
    pm = {'release_id': RELEASE, 'task': task, 'selection_rule': 'rows with column task equal to the part task (a filter only; no value was recomputed)',
          'source_tables_sha256': {'meta_dataset_seed_level.parquet': src_sha['seed_level'], 'meta_dataset_seed_agg.parquet': src_sha['seed_agg']},
          'source_tables_shape': {'seed_level': [tables['seed_level'].num_rows, tables['seed_level'].num_columns], 'seed_agg': [tables['seed_agg'].num_rows, tables['seed_agg'].num_columns]},
          'part_tables': {k: {'file': v['file'], 'rows': v['rows'], 'columns': v['columns']} for k, v in info.items()},
          'files_sha256': files, 'files_sha256_note': 'every file of the archive except PART_MANIFEST.json and SHA256SUMS.txt',
          'parquet_writer': {'library': 'pyarrow', 'version': pa.__version__, 'compression': 'snappy', 'format_version': '2.6'},
          'doi_data_record': DOI_D, 'doi_code_record': DOI_S}
    (stage / 'PART_MANIFEST.json').write_text(json.dumps(pm, indent=1, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    sums = {p.name: sha(p) for p in sorted(stage.iterdir()) if p.name != 'SHA256SUMS.txt'}
    (stage / 'SHA256SUMS.txt').write_text(''.join(f'{h}  {n}\n' for n, h in sums.items()), encoding='utf-8', newline='\n')
    write_zip(stage, OUT / f'{root}.zip', root)
    print(task, {k: (v['rows'], v['columns']) for k, v in info.items()}, (OUT / f'{root}.zip').stat().st_size, 'bytes')
