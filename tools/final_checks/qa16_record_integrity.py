"""QA16 (file integrity) on the final file set of the data record: the two part archives, the release folder they were built from and PART_DERIVATION.json.
usage: python qa16_record_integrity.py --final FINAL_DIR --zips ZIP_DIR --stats STATS_DIR --derivation PART_DERIVATION.json --out OUT_CSV
Every row compares an expected value (listed in a sha256 list, a manifest or a derivation file) with a value recomputed here.
Not hashed here, because each one holds this check or its outcome: qa_outcomes.csv (in the release folder and in the archives), PART_MANIFEST.json and
SHA256SUMS.txt of each archive (they list the hash of qa_outcomes.csv), and the archives themselves (listed in SHA256SUMS_RECORD.txt, computed after this check).
results.zip is not part of this check (its folder results/checks/ holds the outcome table)."""
import argparse, hashlib, io, json, re, zipfile
from pathlib import Path
import pyarrow.compute as pc, pyarrow.parquet as pq
import pandas as pd
ap = argparse.ArgumentParser()
for k in ('final', 'zips', 'stats', 'derivation', 'out'): ap.add_argument('--' + k, required=True)
a = ap.parse_args(); F, Z, S = Path(a.final), Path(a.zips), Path(a.stats)
sha = lambda b: hashlib.sha256(b).hexdigest()
fsha = lambda p: sha(Path(p).read_bytes())
rows = []
def add(scope, f, exp, act): rows.append(dict(scope=scope, file=f, expected=str(exp), actual=str(act), match=str(exp) == str(act)))
SELF = {'QA/qa_outcomes.csv'}
for ln in (F / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
    if not ln.strip(): continue
    h, n = re.split(r'  | \*', ln.strip(), maxsplit=1); n = n.lstrip('./')
    if n in SELF: continue
    add('release folder SHA256SUMS.txt', n, h, fsha(F / n))
man = json.loads((F / 'meta_release_manifest.json').read_text(encoding='utf-8'))
T = {'seed_level': F / 'meta_dataset_seed_level.parquet', 'seed_agg': F / 'meta_dataset_seed_agg.parquet'}
for k, p in T.items():
    add('manifest table hash', p.name, man[f'{k}_sha256'], fsha(p))
    add('manifest row count', p.name, man[f'n_rows_{k}'], pq.ParquetFile(p).metadata.num_rows)
der = json.loads(Path(a.derivation).read_text(encoding='utf-8'))
for n, h in der['source_tables'].items(): add('derivation file: source table hash', n, h['sha256'], fsha(F / n))
stat_sums = {}
for ln in (S / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
    if ln.strip(): h, n = ln.split('  ', 1); stat_sums[n] = h
EXPECT = lambda t: sorted(['PART_MANIFEST.json', 'README.md', 'SHA256SUMS.txt', 'meta_column_dictionary.csv', f'meta_dataset_seed_agg_{t}.parquet', f'meta_dataset_seed_level_{t}.parquet', 'meta_release_manifest.json', 'qa_outcomes.csv', f'column_statistics_seed_agg_{t}.csv', f'column_statistics_seed_level_{t}.csv'])
tasks = {k: pq.read_table(p, columns=['task'])['task'] for k, p in T.items()}
for t in ('CQ', 'LO'):
    zp = Z / f'meta_dataset_{t}.zip'; add('file set of the record', zp.name, 'present', 'present' if zp.exists() else 'absent')
    z = zipfile.ZipFile(zp); names = [i.filename for i in z.infolist()]
    add('archive entries', zp.name, '; '.join(f'meta_dataset_{t}/{n}' for n in sorted(EXPECT(t))), '; '.join(names) if names == sorted(names) else '; '.join(sorted(names)))
    rd = lambda n: z.read(f'meta_dataset_{t}/{n}')
    ls = {}
    for ln in rd('SHA256SUMS.txt').decode('utf-8').splitlines():
        if ln.strip(): h, n = ln.split('  ', 1); ls[n] = h
    for n in sorted(EXPECT(t)):
        if n in ('qa_outcomes.csv', 'PART_MANIFEST.json', 'SHA256SUMS.txt'): continue
        add('archive member against the archive SHA256SUMS.txt', f'{zp.name}:{n}', ls.get(n), sha(rd(n)))
    for n, src in (('meta_column_dictionary.csv', F / 'meta_column_dictionary.csv'), ('meta_release_manifest.json', F / 'meta_release_manifest.json')):
        add('archive member against the release folder', f'{zp.name}:{n}', fsha(src), sha(rd(n)))
    for k in ('seed_level', 'seed_agg'):
        n = f'column_statistics_{k}_{t}.csv'; add('archive member against the statistics package', f'{zp.name}:{n}', stat_sums[n], sha(rd(n)))
        n = f'meta_dataset_{k}_{t}.parquet'; d = [x for x in der['derived_tables'] if x['file'] == n][0]
        add('archive member against derivation file: table hash', f'{zp.name}:{n}', d['sha256'], sha(rd(n)))
        pf = pq.ParquetFile(io.BytesIO(rd(n)))
        add('part table rows (task rows of the release table)', f'{zp.name}:{n}', int(pc.sum(pc.equal(tasks[k], t).cast('int64')).as_py()), pf.metadata.num_rows)
        add('derivation file: rows of the part table', f'{zp.name}:{n}', d['rows'], pf.metadata.num_rows)
        add('derivation file: columns of the part table', f'{zp.name}:{n}', d['columns'], pf.metadata.num_columns)
        add('derivation file: source table of the part table', f'{zp.name}:{n}', d['source_sha256'], fsha(T[k]))
D = pd.DataFrame(rows); D.to_csv(a.out, index=False, lineterminator='\n')
print(D.groupby('scope').match.agg(['size', 'sum']).to_string()); print('QA16', 'PASS' if D.match.all() else 'FAIL', len(D), int(D.match.sum()))
