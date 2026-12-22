# -*- coding: utf-8 -*-
"""QA21 conditions 3, 4 and 5 for release r3 (addendum run).
Condition 3: preprocessor fitted on TRAIN only. Condition 4: no cell of an unavailable (future) phase filled. Both read from the S1 imputation manifests on the Drive
(15 states per task, re-read now) and applied to every run of the release through the run -> S1-state link recorded in the r2 per-run tables (task, window, pipeline).
Condition 5: imputer_predictors contain no is_label_proxy = 1 feature. The predictor lists come from fitted_pipeline.joblib of the 12 S1 states with a multivariate imputer; the file is
content-addressed: the sha256 recorded now on the Drive (sha256.json) is compared with the sha256 of the file that was read for release r2; when equal, the stored list of that file is evaluated again.
Rules of condition 5 are those of tools/delivery_20261126/qa21_leak_guard/qa21_c_predictors_vs_proxy.py (copied names), as the registered phase-variant rule (suffix _P1.._P4 stripped);
variant: decision 67 of 2026-12-05 (coverage families kept as observed behaviour up to the phase cutoff).
Env: TEMPO_DRIVE_ROOT_ID. usage: python qa21_cond345_r3.py --s1 DIR --r2ev DIR --out DIR"""
import argparse, glob, json, os, re, subprocess
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument('--s1', required=True); ap.add_argument('--r2ev', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args(); OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
RC = ['rclone', '--drive-root-folder-id', os.environ['TEMPO_DRIVE_ROOT_ID']]
LO_CANON = {'performance_score', 'video_weight', 'assignment_weight', 'exam_weight', 'course_weight_total', 'watched_videos', 'video_counts', 'watch_percent', 'video_catalog_coverage',
            'assignment_problem_catalog_count', 'exam_problem_catalog_count', 'assignment_best_correct_sum', 'exam_best_correct_sum', 'assignment_ratio_catalog', 'exam_ratio_catalog',
            'problem_catalog_coverage', 'problem_score_catalog_coverage', 'tempo_legacy_unclipped_score', 'tempo_legacy_score_clipped'}
CQ_AUDIT = (r"(?:catalog_)?coverage$|_coverage$", r"score_fraction|correct_ratio|watch_ratio", r"video_ratio|problem_ratio", r"scaled_watch|watch_count_scaled|scaled_attempts", r"^(?:coelo|afelo|acelo|triad_distance)_")
CQ_EXEMPT_8 = {'problem_count', 'exercise_count', 'problem_context_count', 'score_sum', 'correct_problem_count', 'attempts_sum', 'problem_catalog_coverage', 'problem_score_catalog_coverage'}
COVERAGE67 = {'LO': {'video_catalog_coverage', 'problem_catalog_coverage', 'problem_score_catalog_coverage'}, 'CQ': {'video_catalog_coverage', 'commented_resource_catalog_coverage'}}

# ---- S1 states: conditions 3 and 4
st = []
for task in ['CQ', 'LO']:
    for f in sorted(glob.glob(f'{a.s1}/{task}/W*/V*/attempt_id=*/run_manifest.json')):
        m = json.load(open(f, encoding='utf-8')); sp = m.get('splits') or {}
        tr = (sp.get('train') or {}).get('rows')
        fut = float(sum(x.get('future_imputed_cells', 0) for x in sp.values()))
        sc = m.get('scaling_contract') or {}
        st.append(dict(task=task, window_id=m['window_id'], pipeline_id=m['pipeline_id'], n_splits=len(sp), fit_scope=m.get('fit_scope'), fit_rows=m.get('fit_rows'), train_rows=tr,
                       validation_test_mode=sc.get('validation_test'), scaler_fit_scope=sc.get('fit_scope'), future_imputed_cells_total=fut,
                       cond3_ok=bool(str(m.get('fit_scope')).startswith('TRAIN') and m.get('fit_rows') <= tr and sc.get('validation_test') == 'TRANSFORM_ONLY' and str(sc.get('fit_scope')).startswith('TRAIN_ONLY')),
                       cond4_ok=fut == 0.0, preprocessor_sha256=(m.get('preprocessor_sha256') or '').split(':')[-1]))
S1 = pd.DataFrame(st); S1.to_csv(OUT / 'qa21_s1_states_cond3_cond4.csv', index=False)

# ---- link run -> S1 state (r2 per-run tables) and per-run result
runs = []
for f in sorted(glob.glob(f'{a.r2ev}/qa5_units/*_qa_runs.csv')):
    d = pd.read_csv(f, usecols=['unit', 'window_id', 'pipeline_id', 's1_pipeline'])
    d['task'] = d.unit.str[:2]; runs.append(d)
R = pd.concat(runs, ignore_index=True)
# runs whose S1 link is not in the per-unit table: the extension table of the r2 link step (task, model, seed, window, pipeline -> linked_s1_pipeline)
E = pd.read_csv(f'{a.r2ev}/qa5m_link_extension_v2.csv', usecols=['task', 'model', 'seed', 'window', 'pipeline', 'linked_s1_pipeline'])
E['unit'] = E.task + '_' + E.model + '_seed' + E.seed.astype(str); E = E.rename(columns={'window': 'window_id', 'pipeline': 'pipeline_id', 'linked_s1_pipeline': 's1_ext'})
R = R.merge(E[['unit', 'window_id', 'pipeline_id', 's1_ext']], on=['unit', 'window_id', 'pipeline_id'], how='left')
R['s1_pipeline'] = R.s1_pipeline.fillna(R.s1_ext); R = R.drop(columns=['s1_ext'])
R = R.merge(S1[['task', 'window_id', 'pipeline_id', 'cond3_ok', 'cond4_ok']].rename(columns={'pipeline_id': 's1_pipeline'}), on=['task', 'window_id', 's1_pipeline'], how='left')
R['linked'] = R.s1_pipeline.notna() & R.cond3_ok.notna()
R.drop(columns=['task']).to_csv(OUT / 'qa21_runs_cond3_cond4.csv', index=False)
summ = dict(n_runs_in_link_table=len(R), n_units=int(R.unit.nunique()), n_runs_linked_to_s1_state=int(R.linked.sum()),
            cond3_pass=int((R.cond3_ok == True).sum()), cond3_fail=int((R.cond3_ok == False).sum()), cond4_pass=int((R.cond4_ok == True).sum()), cond4_fail=int((R.cond4_ok == False).sum()))
json.dump(summ, open(OUT / 'qa21_cond3_cond4_summary.json', 'w'), indent=1)
print(summ)

# ---- condition 5
L = pd.read_csv(f'{a.r2ev}/qa21_c_predictor_list_long.csv'); S = pd.read_csv(f'{a.r2ev}/qa21_c_imputer_predictors_by_state.csv')
rows = []
for r in S.itertuples():
    rel = glob.glob(f'{a.s1}/{r.task}/{r.window}/{r.pipeline}/attempt_id=*/run_manifest.json')[0].replace('\\', '/')
    attempt = rel.split('/')[-2]
    base = f'{r.task}/L1_runs/S1_imputation/old/complete_seed20260922/{r.window}/{r.pipeline}/{attempt}/fitted_preprocessors/sha256.json'
    out = subprocess.run(RC + ['cat', f'gdrive:{base}'], capture_output=True, text=True)
    drive_sha = json.loads(out.stdout)['fitted_pipeline.joblib'].split(':')[-1] if out.returncode == 0 else None
    preds = L[(L.task == r.task) & (L.window == r.window) & (L.pipeline == r.pipeline)].predictor.tolist()
    if r.task == 'LO':
        main_hits = sorted({p for p in preds if p in LO_CANON})
    else:
        main_hits = sorted({p for p in preds if any(re.search(x, p.lower()) for x in CQ_AUDIT) and p not in CQ_EXEMPT_8})
    var_hits = sorted(set(main_hits) - COVERAGE67[r.task])
    rows.append(dict(task=r.task, window_id=r.window, pipeline_id=r.pipeline, n_predictors_base=len(preds), joblib_sha256_now_on_drive=drive_sha, joblib_sha256_read_for_r2=r.joblib_sha256,
                     joblib_unchanged=(drive_sha == r.joblib_sha256), proxy_names_registered_rule=';'.join(main_hits), n_proxy_registered_rule=len(main_hits),
                     proxy_names_variant_decision67=';'.join(var_hits), n_proxy_variant_decision67=len(var_hits), predictor_list_sha256=r.predictor_list_sha256))
C5 = pd.DataFrame(rows); C5.to_csv(OUT / 'qa21_cond5_imputer_predictors_by_state.csv', index=False)
print(C5[['task', 'window_id', 'pipeline_id', 'joblib_unchanged', 'n_proxy_registered_rule', 'n_proxy_variant_decision67']].to_string())
