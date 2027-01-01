"""Merge the later QA evidence into the r3 and R4 QA outcome tables (QA07 on stored predictions, QA13 per-run checkpoint, QA11/QA12 partial).
Rows are replaced only where the evidence folders exist; statuses follow the evidence (PASS / PARTIAL / NOT_RUN), notes state the limits.
usage: python tools/merge_qa_extra.py"""
import hashlib, json
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; W = ROOT / 'work'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
q7r3 = json.loads((W / 'qa07/up_r3/QA07_summary_r3.json').read_text(encoding='utf-8')); q7r4 = json.loads((W / 'qa07/up_r4/QA07_summary_r4.json').read_text(encoding='utf-8'))
print(list(q7r3)[:12])
v = pd.read_csv(W / 'qa111213/evidence/qa13_per_run_final.csv')
v3, v4 = v[v.scope == 'r3'], v[v.scope != 'r3']
print(v.verdict.value_counts().to_dict(), len(v3), len(v4))
def row(df, q, status, unit, n, npass, nfail, ev, note):
    i = df.index[df.check_id == q][0]
    df.loc[i, ['unit', 'n_units_checked', 'n_pass', 'n_fail', 'status', 'evidence_file', 'evidence_sha256', 'note']] = [str(x) for x in (unit, n, npass, nfail, status, ev, sha(W / ev) if ev else '', note)]
for tag, qa07, folder, vs, csv, evroot in (('r3', q7r3, 'qa07/up_r3', v3, W / 'r3_qa/out/qa_outcomes_release_r3.csv', 'r3_qa/out'), ('R4', q7r4, 'qa07/up_r4', v4, W / 'r4_qa/qa_outcomes_release_r4.csv', 'r4_qa')):
    df = pd.read_csv(csv, encoding='utf-8-sig', dtype=str)
    f7 = f"{folder}/QA07_summary_{'r3' if tag == 'r3' else 'r4'}.json"
    row(df, 'QA07', 'PASS' if qa07['files_fail'] == 0 else 'FAIL', 'prediction files', qa07['files_checked'], qa07['files_pass'], qa07['files_fail'], f7,
        f"QA07 is defined by the code team (the original wording in the scenario is not in the repository; the repository only records 'Σprob = 1 and y_pred = argmax'): 7 checks on each prediction file (all columns present, no NaN/inf, probabilities in [0,1], |Σprob-1| <= 1e-4, y_pred = argmax, no duplicate enrollment_id_hash, number of rows = n_eval_samples of the ALL row in the facts). {qa07['runs_checked']} runs, {qa07['rows_checked']:,} rows; largest Σprob error {qa07['max_abs_sum_error']:.3g}; no ties, no argmax mismatch. Scope: {'204 CQ seed 42 re-runs of r3 (the other r3 runs were accepted in the 26-27/11 round)' if tag == 'r3' else '252 R4 runs'}.")
    ok13 = int((vs.verdict_final.astype(str).str.upper() == 'OK').sum())
    row(df, 'QA13', 'PASS' if ok13 == len(vs) else 'FAIL', 'runs', len(vs), ok13, len(vs) - ok13, 'qa111213/evidence/qa13_per_run_final.csv',
        'Per run: sha256 of model.pt, layout embedded in the checkpoint = feature_layout.json, best_epoch in the checkpoint = recorded value, layout hash matches the recorded value. Limit: a checkpoint file does not by itself prove that the predictions were produced from it; the basis for "one checkpoint for all four phases" is the code (model/shared_phase.py lines 219-227, tools/vastai_train_shared.py lines 262, 278-281). Note: the intermediate columns `verdict`/`history_selected_epoch` are not used as evidence for the 92 LO runs of R4 (train_history comes after the prediction files in run.tar.gz, so it could not be read in the first-part check of the file); the conclusion rests on `verdict_final` (best_epoch in the checkpoint = value recorded in the manifest/facts) and on one LO run compared by hand with train_history (epoch 5 = the epoch with the largest (macro-F1, -CE)). Scope: ' + ('204 new r3 runs (the remaining 1,632 runs: 26-27/11 round).' if tag == 'r3' else '252 R4 runs.'))
    if tag == 'r3':
        row(df, 'QA12', 'PARTIAL', 'input files / manifests', 204, 0, 0, 'qa111213/evidence/qa12_r3_204_run_inputs.csv',
            'Partial, at manifest level: the 75 CQ and LO evaluation files all come from IMPUTATION_ONLY of the parent imputer; 204/204 r3 run manifests read validation/test in the directory of the parent pipeline, 144 balanced runs read balanced_train.parquet. The prediction hashes have not yet been compared with the real enrollment set, so PASS is not recorded.')
        row(df, 'QA11', 'PARTIAL', 'S1 runs', 15, 0, 0, 'qa111213/evidence/qa11_s1_canonical_runs.csv',
            'Partial and with a contradiction that the author side needs to confirm: CQ 0/15 official S1 runs have a quality profile on Modal; LO has 15/15 but n_cells_imputed_in_unavailable on TEST is > 0 and the QA flag is False (the counter is even larger than n_cells_imputed, so the meaning of the counter needs confirmation). The 26/11 round had recorded PASS using a different quantity (future cells imputed = 0). Neither PASS nor FAIL is recorded.')
    else:
        row(df, 'QA12', 'PARTIAL', 'runs', 252, 0, 0, 'qa111213/evidence/qa12_manifest_sources.csv', 'R4 has only the V0 pipeline, so there are no synthetic samples; evidence at manifest level (evaluation taken from the directory of the parent imputer). The prediction hashes have not yet been compared with the real enrollment set.')
    df.to_csv(csv, index=False, encoding='utf-8-sig'); print(tag, df[['check_id', 'status']].set_index('check_id').status.to_dict())
