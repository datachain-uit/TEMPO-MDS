"""Checks V1 to V6 of the split of the meta-dataset into two part archives (meta_dataset_CQ.zip, meta_dataset_LO.zip).
usage: python check_meta_dataset_split.py --final FINAL_DIR --zips ZIP_DIR --stats-zip column_statistics_by_part.zip
V1 rows and columns of the four part tables; V2 column names, order and types equal to the final tables; V3 seed-level parts joined and sorted by meta_obs_id equal
the final table cell by cell (null cells at the same positions; floats bit by bit; text and integers equal); V4 the same for the seed-aggregated table sorted by the
eight key columns; V5 copied files byte for byte (sha256 equal to SHA256SUMS.txt of the final folder); V6 the four column-statistics files equal to SHA256SUMS.txt of the
statistics package. Extra: SHA256SUMS.txt and PART_MANIFEST.json of each archive match the archive content. Exit code 1 if any check fails."""
import argparse, hashlib, io, json, re, sys, zipfile
from pathlib import Path
import numpy as np, pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq

ap = argparse.ArgumentParser(); ap.add_argument('--final', required=True); ap.add_argument('--zips', required=True); ap.add_argument('--stats-zip', required=True); ap.add_argument('--qa-source', default='QA/qa_outcomes.csv'); ap.add_argument('--stats-root', default='column_statistics_by_part')
args = ap.parse_args(); FINAL, ZIPS = Path(args.final), Path(args.zips)
KEYS = ['task', 'window_id', 'pipeline_id', 'model_name', 'eval_split', 'phase_id', 'subgroup_axis', 'subgroup_value']
res = []
def chk(name, ok, detail=''):
    res.append(ok); print(('PASS ' if ok else 'FAIL ') + name + (' | ' + detail if detail else ''), flush=True)
sha = lambda b: hashlib.sha256(b).hexdigest()
zf = {t: zipfile.ZipFile(ZIPS / f'meta_dataset_{t}.zip') for t in ('CQ', 'LO')}
def member(t, name): return zf[t].read(f'meta_dataset_{t}/{name}')
def table(t, name): return pq.read_table(io.BytesIO(member(t, name)))
src = {'seed_level': pq.read_table(FINAL / 'meta_dataset_seed_level.parquet'), 'seed_agg': pq.read_table(FINAL / 'meta_dataset_seed_agg.parquet')}
part = {(k, t): table(t, f'meta_dataset_{k}_{t}.parquet') for k in src for t in ('CQ', 'LO')}
print('source tables:', {k: (v.num_rows, v.num_columns) for k, v in src.items()})
EXPECT = {'seed_level': (36720, 561), 'seed_agg': (12240, 1797)}
# V1
for (k, t), tb in part.items():
    chk(f'V1 {k} {t}: rows and columns', (tb.num_rows, tb.num_columns) == EXPECT[k], f'{tb.num_rows} x {tb.num_columns}')
    chk(f'V1 {k} {t}: every row has task = {t}', pc.all(pc.equal(tb['task'], t)).as_py())
for k in src: chk(f'V1 {k}: the two parts add up to the final table', part[(k, 'CQ')].num_rows + part[(k, 'LO')].num_rows == src[k].num_rows)
# V2
for (k, t), tb in part.items():
    chk(f'V2 {k} {t}: column names, order and types equal to the final table', tb.schema.names == src[k].schema.names and [str(f.type) for f in tb.schema] == [str(f.type) for f in src[k].schema])
def same_column(a, b):
    a, b = a.combine_chunks() if isinstance(a, pa.ChunkedArray) else a, b.combine_chunks() if isinstance(b, pa.ChunkedArray) else b
    if a.type != b.type or len(a) != len(b): return False
    na, nb = pc.is_null(a).to_numpy(zero_copy_only=False), pc.is_null(b).to_numpy(zero_copy_only=False)
    if not np.array_equal(na, nb): return False
    if pa.types.is_null(a.type): return True
    if pa.types.is_floating(a.type):
        x = pc.fill_null(a, 0).to_numpy(zero_copy_only=False); y = pc.fill_null(b, 0).to_numpy(zero_copy_only=False)
        view = np.uint64 if x.dtype.itemsize == 8 else np.uint32
        return np.array_equal(x.view(view), y.view(view))
    if pa.types.is_boolean(a.type): return pc.fill_null(a, False).equals(pc.fill_null(b, False))
    if pa.types.is_integer(a.type): return pc.fill_null(a, 0).equals(pc.fill_null(b, 0))
    if pa.types.is_string(a.type) or pa.types.is_large_string(a.type): return pc.fill_null(a, '').equals(pc.fill_null(b, ''))
    return a.equals(b)
def compare(joined, ref, order, label):
    ia = pc.sort_indices(joined, sort_keys=[(c, 'ascending') for c in order]); ib = pc.sort_indices(ref, sort_keys=[(c, 'ascending') for c in order])
    j, r = joined.take(ia), ref.take(ib)
    bad = [c for c in r.schema.names if not same_column(j[c], r[c])]
    chk(label, not bad, f'{r.num_columns} columns x {r.num_rows} rows compared' + (f'; differing columns: {bad[:8]}' if bad else ''))
# V3
sl = pa.concat_tables([part[('seed_level', 'CQ')], part[('seed_level', 'LO')]])
chk('V3 meta_obs_id is unique and not null in the final table', src['seed_level']['meta_obs_id'].null_count == 0 and len(pc.unique(src['seed_level']['meta_obs_id'])) == src['seed_level'].num_rows)
compare(sl, src['seed_level'], ['meta_obs_id'], 'V3 seed-level parts joined and sorted by meta_obs_id equal the final table cell by cell')
# V4
ka = src['seed_agg'].select(KEYS)
dup = ka.num_rows - len(ka.group_by(KEYS).aggregate([]))
chk('V4 the eight key columns identify every row of the final seed-aggregated table', dup == 0, f'duplicate keys: {dup}')
ag = pa.concat_tables([part[('seed_agg', 'CQ')], part[('seed_agg', 'LO')]])
compare(ag, src['seed_agg'], KEYS, 'V4 seed-aggregated parts joined and sorted by the eight key columns equal the final table cell by cell')
# V5
listed = {}
for ln in (FINAL / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
    if ln.strip(): h, n = re.split(r' \*|  ', ln.strip(), maxsplit=1); listed[n.lstrip('./')] = h
for t in ('CQ', 'LO'):
    for name, key in (('meta_column_dictionary.csv', 'meta_column_dictionary.csv'), ('qa_outcomes.csv', args.qa_source), ('meta_release_manifest.json', 'meta_release_manifest.json')):
        chk(f'V5 {t}: {name} equals the final folder (sha256 of SHA256SUMS.txt)', sha(member(t, name)) == listed[key])
# V6
with zipfile.ZipFile(args.stats_zip) as sz:
    sums = {}
    for ln in sz.read(args.stats_root + '/SHA256SUMS.txt').decode('utf-8').splitlines():
        if ln.strip(): h, n = re.split(r'  ', ln.strip(), maxsplit=1); sums[n.strip()] = h
for t in ('CQ', 'LO'):
    for k in ('seed_level', 'seed_agg'):
        n = f'column_statistics_{k}_{t}.csv'; chk(f'V6 {t}: {n} equals the statistics package', sha(member(t, n)) == sums[n])
# extra
for t in ('CQ', 'LO'):
    names = [i.filename for i in zf[t].infolist()]
    chk(f'extra {t}: every entry sits under meta_dataset_{t}/ and entries are sorted', all(n.startswith(f'meta_dataset_{t}/') for n in names) and names == sorted(names), f'{len(names)} entries')
    ls = {ln.split('  ', 1)[1]: ln.split('  ', 1)[0] for ln in member(t, 'SHA256SUMS.txt').decode('utf-8').splitlines() if ln.strip()}
    chk(f'extra {t}: SHA256SUMS.txt matches the archive', all(sha(member(t, n)) == h for n, h in ls.items()) and set(ls) == {n.split('/', 1)[1] for n in names} - {'SHA256SUMS.txt'}, f'{len(ls)} files')
    pm = json.loads(member(t, 'PART_MANIFEST.json')); chk(f'extra {t}: PART_MANIFEST.json file hashes match', all(sha(member(t, n)) == h for n, h in pm['files_sha256'].items()))
    chk(f'extra {t}: PART_MANIFEST.json source hashes equal the final tables', pm['source_tables_sha256']['meta_dataset_seed_level.parquet'] == listed['meta_dataset_seed_level.parquet'] and pm['source_tables_sha256']['meta_dataset_seed_agg.parquet'] == listed['meta_dataset_seed_agg.parquet'])
print(f'RESULT: {sum(res)} of {len(res)} checks passed'); sys.exit(0 if all(res) else 1)
