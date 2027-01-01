"""Build a traceable CQ PatchTST V0 report from the three downloaded runs."""
from __future__ import annotations
import os

import hashlib
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'CQ/resuilt/cq_patchtst_v0_current_seed42_r21'
AUDIT = ROOT / 'CQ/resuilt/cq_patchtst_v0_current_seed42_r21_audit/CQ/PATCHTST/seed=42'
PILOT = ROOT / 'CQ/resuilt/cq_patchtst_v0_seed42_20261023'
R4 = Path(os.environ.get('CD3_JOBS_ROOT', 'data/Jobs')) / 'CQ/organized_moved_20261029/L2_facts/fact_exports/cq_recurrent_allfamilies_grid_r4_20261023'
OUT = ROOT / 'CQ/resuilt/cq_patchtst_v0_current_seed42_r21_report'
DOC = ROOT / 'CQ/docs/REPORT_CQ_PATCHTST_V0_CURRENT_2026-10-31.docx'
WINDOWS = ('W1', 'W2', 'W3')
KEYS = ['window_id', 'eval_split', 'phase_id']
CLASSES = ('warning', 'average', 'good')
EXPECTED_STATIC = ['ex_counts', 'gender', 'primary_risk_set', 'resource_count',
    'school_avg_bio_length_chars', 'school_avg_motto_length_chars', 'school_count',
    'teacher_avg_bio_length_chars', 'teacher_count', 'teacher_org_count', 'window_duration_seconds']


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fmt(v, digits=4):
    return '—' if pd.isna(v) else f'{float(v):.{digits}f}'


def table(doc, headers, records, fontsize=10):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = 'Table Grid'
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = True
    for i, h in enumerate(headers):
        cell = t.rows[0].cells[i]
        cell.text = str(h)
        tcpr = cell._tc.get_or_add_tcPr()
        shading = OxmlElement('w:shd'); shading.set(qn('w:fill'), '1F4E78'); tcpr.append(shading)
        for run in cell.paragraphs[0].runs:
            run.bold = True; run.font.color.rgb = RGBColor(255,255,255)
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    for row in records:
        cells = t.add_row().cells
        for i, value in enumerate(row): cells[i].text = str(value)
    for row in t.rows:
        for cell in row.cells:
            for para in cell.paragraphs:
                para.paragraph_format.space_after = Pt(0)
                for run in para.runs:
                    run.font.name = 'Calibri'; run.font.size = Pt(fontsize)
    doc.add_paragraph()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    audit_manifest = json.loads((AUDIT/'audit_manifest.json').read_text(encoding='utf-8'))
    receipt = json.loads((RUNS/'download_verification.json').read_text(encoding='utf-8'))
    risk_audit_path=ROOT/'CQ/resuilt/cq_primary_risk_set_audit_20261031/audit.json'
    risk_audit=json.loads(risk_audit_path.read_text(encoding='utf-8'))
    assert risk_audit['source_constant_one'] and risk_audit['v0_input_constant_zero'] and len(risk_audit['files'])==18
    replay_current=json.loads((OUT/'current_epoch1_replay_receipt.json').read_text(encoding='utf-8'))
    assert replay_current['pass']
    assert audit_manifest['runs'] == 3 and audit_manifest['bootstrap_repetitions'] == 2000
    assert audit_manifest['release_id'] == 'CQ_V2_2' and len(receipt['runs']) == 3
    run_records=[]; histories=[]; raw_metrics=[]; pilot_metrics=[]; pilot_sanity=[]
    pilot_layouts={}; current_layouts={}
    for w in WINDOWS:
        p=RUNS/'CQ'/w/'V0/PATCHTST/seed=42'
        m=json.loads((p/'run_manifest.json').read_text(encoding='utf-8'))
        layout=json.loads((p/'feature_layout.json').read_text(encoding='utf-8'))
        recorded = next(x['run_manifest_sha256'] for x in receipt['runs'] if x['window']==w)
        assert sha(p/'run_manifest.json') == recorded
        assert (m['task'],m['window_id'],m['pipeline_id'],m['model_name'],m['seed']) == ('CQ',w,'V0','PATCHTST',42)
        assert (m['release_id'],m['split_version'],m['phase_version']) == ('CQ_V2_2','v2_2','wide_prefix_v2_2')
        assert (m['batch_size'],m['micro_batch_size'],m['accumulation_steps']) == (2048,512,4)
        assert m['static_layout_policy']=='current' and m['run_purpose']=='PRIMARY_GRID'
        assert layout['static_columns']==EXPECTED_STATIC and 'timeline_source' not in layout['static_columns']
        current_layouts[w]=sha(p/'feature_layout.json')
        h=pd.read_parquet(p/'train_history.parquet').copy(); h.insert(0,'window_id',w); histories.append(h)
        metrics=pd.read_parquet(p/'metrics_overall.parquet'); assert len(metrics)==8; raw_metrics.append(metrics)
        old=PILOT/w
        old_layout=json.loads((old/'feature_layout.json').read_text(encoding='utf-8'))
        pilot_layouts[w]=sha(old/'feature_layout.json')
        assert len(old_layout['static_columns'])==12 and 'timeline_source' in old_layout['static_columns']
        pm=pd.read_parquet(old/'metrics_overall.parquet').copy(); pilot_metrics.append(pm)
        run_records.append({'window':w,'best_epoch':m['best_epoch'],'epochs_run':len(h),
          'best_validation_macro_f1':float(h.validation_macro_f1_mean_p1_p4.max()),
          'elapsed_seconds':m['elapsed_seconds'],'train_seconds':h.train_seconds.sum(),
          'energy_gpu_estimated_kwh':m.get('energy_gpu_estimated_kwh'),
          'energy_measurement_type':m.get('energy_measurement_type'),
          'runner_git_commit':m.get('runner_git_commit'),'layout_sha256':current_layouts[w],
          'pilot_layout_sha256':pilot_layouts[w], 'data_release_id':m.get('data_release_id'),
          'train_rows':m.get('train_rows'),'validation_rows':m.get('validation_rows'),
          'test_rows':m.get('test_rows',{}).get('P1')})
    assert len({r['data_release_id'] for r in run_records}) == 1
    assert run_records[0]['data_release_id']==audit_manifest['data_release_id']
    run_df=pd.DataFrame(run_records); history=pd.concat(histories,ignore_index=True)
    selection=pd.read_parquet(AUDIT/'checkpoint_selection.parquet')
    sanity=pd.read_parquet(AUDIT/'sanity_components.parquet')
    slices=pd.read_parquet(AUDIT/'evaluation_slices.parquet')
    cls=pd.read_parquet(AUDIT/'metrics_per_class.parquet')
    boot=pd.read_parquet(AUDIT/'bootstrap_metrics_per_class.parquet')
    assert (len(selection),len(sanity),len(slices),len(cls),len(boot))==(3,24,72,72,216)
    for row in run_records:
        selected=selection[selection.window_id==row['window']].iloc[0]
        assert int(selected.best_epoch)==int(row['best_epoch'])
        assert abs(float(selected.best_score)-row['best_validation_macro_f1']) < 1e-12
    assert not sanity.duplicated(KEYS).any() and int(sanity.prediction_nan_inf_count.sum())==0
    assert not sanity[['acctempo_m3','macro_f1','balanced_acc','s_perf','s_san_plus','s_nan','s_maj_jsd','s_ent','s_drift','s_eff','s_leak']].isna().any().any()
    assert set(boot.bootstrap_repetitions)=={2000} and set(boot.bootstrap_method)=={'stratified_binomial_equivalent_v1'}
    assert set(sanity.s_leak_probe_fit_once)=={True} and all(sanity.s_leak_probe_n_eval==sanity.n_eval_samples)
    ci=boot[boot.metric_name=='recall'][KEYS+['class_code','ci_lower','ci_upper','bootstrap_method','bootstrap_repetitions']]
    class_ci=cls.merge(ci,on=KEYS+['class_code'],validate='one_to_one'); assert len(class_ci)==72
    rec=pd.read_parquet(R4/'cq_family_pipeline_window_phase_metrics.parquet')
    assert len(rec)==1632
    rec=rec[(rec.pipeline_id=='V0') & (rec.seed==42)].copy()
    assert len(rec)==96 and set(rec.model_name)=={'RNN','LSTM','GRU','BILSTM'}
    # Identical enrollment counts and class supports are necessary checks, not proof of identical cohort membership.
    sup=cls.pivot(index=KEYS,columns='class_index',values='n_support')
    for row in rec.itertuples(index=False):
        k=(row.window_id,row.eval_split,row.phase_id)
        assert tuple(int(z) for z in row.per_class_support)==tuple(int(sup.loc[k,i]) for i in range(3))
    paired=sanity[KEYS+['n_eval_samples','acctempo_m3','macro_f1','balanced_acc']].rename(columns={'acctempo_m3':'PATCHTST_current'})
    for family in ('RNN','LSTM','GRU','BILSTM'):
        q=rec[rec.model_name==family][KEYS+['acctempo_m3']].rename(columns={'acctempo_m3':family})
        paired=paired.merge(q,on=KEYS,validate='one_to_one')
    old_s=pd.read_parquet(PILOT/'audits_v0_seed42/CQ/PATCHTST/seed=42/sanity_components.parquet')
    old_s=old_s[KEYS+['acctempo_m3','macro_f1','balanced_acc']].rename(columns={'acctempo_m3':'pilot_acctempo','macro_f1':'pilot_macro_f1','balanced_acc':'pilot_balanced_acc'})
    pilot_compare=sanity[KEYS+['n_eval_samples','acctempo_m3','macro_f1','balanced_acc']].merge(old_s,on=KEYS,validate='one_to_one')
    assert len(pilot_compare)==24 and len(paired)==24
    for name,frame in [('run_contracts',run_df),('training_history',history),('checkpoint_selection',selection),
        ('metrics_and_sanity',sanity),('per_class_recall_ci',class_ci),('bootstrap_all_metrics',boot),
        ('per_class_metrics',cls),('evaluation_slices',slices),
        ('comparison_recurrent_v0',paired),('comparison_old_patchtst_v0',pilot_compare)]:
        frame.to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig')

    doc=Document(); sec=doc.sections[0]; sec.orientation=WD_ORIENT.LANDSCAPE
    sec.page_width=Inches(11.7); sec.page_height=Inches(8.3)
    sec.left_margin=sec.right_margin=Inches(.55); sec.top_margin=sec.bottom_margin=Inches(.55)
    normal=doc.styles['Normal']; normal.font.name='Calibri'; normal.font.size=Pt(9.5)
    title=doc.add_heading('CQ — EVALUATION OF PATCHTST V0, CURRENT LAYOUT',0); title.alignment=WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph('CQ V2.2 · seed 42 · W1–W3 · P1–P4 · results and audit downloaded on 31/10/2026')
    doc.add_heading('1. Conclusion and scope',1)
    doc.add_paragraph('The three V0 runs are complete and have a post-hoc audit; these are seed 42 results and do not represent stability across seeds. AccTEMPO M3 is the primary metric; Macro-F1, balanced accuracy and per-class recall help explain performance. TEST results are reported for information and are not used to select hyperparameters.')
    primary=paired[(paired.window_id=='W1') & (paired.eval_split=='TEST') & (paired.phase_id=='P1')].iloc[0]
    doc.add_paragraph(f"At W1/TEST/P1, PatchTST V0 reaches AccTEMPO {fmt(primary.PATCHTST_current)}; RNN/LSTM/GRU/BiLSTM V0 reach, respectively, {fmt(primary.RNN)}/{fmt(primary.LSTM)}/{fmt(primary.GRU)}/{fmt(primary.BILSTM)}. A small difference in a single cell is not enough to conclude which model is better over the whole grid.")
    w2p4=sanity[(sanity.window_id=='W2') & (sanity.eval_split=='TEST') & (sanity.phase_id=='P4')].iloc[0]
    doc.add_paragraph(f"W2/TEST/P4 has AccTEMPO {fmt(w2p4.acctempo_m3)}, Macro-F1 {fmt(w2p4.macro_f1)} and s_ent {fmt(w2p4.s_ent)}. Performance and the sanity components need to be read together rather than looking at a single aggregate score.")
    doc.add_paragraph('All three runs use the current CQ layout with 11 static columns. The old PatchTST pilot used 12 columns, including timeline_source; the historical recurrent W1/V0 samples of LSTM/GRU/BiLSTM used 13 columns, including timeline_source and split_rule_version. Comparisons across layouts are descriptive; the differences are not attributed to the architecture alone. Counts and support match R4, but the counts alone do not prove that each enrollment is the same.')
    doc.add_paragraph('Check of CQ primary_risk_set: the materializer assigns the constant 1; a full scan at the view confirms this value on TRAIN/VALIDATION and on TEST P1–P4. In all 18 V0 model inputs across the three windows, after preprocessing this column and its mask are both 0; this constant column by itself does not encode information that varies by enrollment. This check does not replace a review of the other static columns or a check of the cohort selection criteria.')
    doc.add_paragraph('Before opening the remaining 48 cells: check the review and contract of the remaining static columns, review the V0 results and agree on opening the grid. The one-epoch replay using the new layout does not match the old pilot, so it is not used to confirm reuse of the three old pilots.')
    doc.add_heading('2. Contract, resources and checkpoints',1)
    doc.add_paragraph('CQ_V2_2 / v2_2 / wide_prefix_v2_2; runner 29da3b2; PRIMARY_GRID; batch 2,048 = 4 × 512; LR 0.001; warm-up 0; no clipping; at most 50 epochs, patience 5; GPU L4, BF16. Energy is a GPU estimate from NVML; CO₂ is not inferred.')
    sel=selection.set_index('window_id')
    table(doc,['W','TRAIN','VALID','TEST/P','Selected epoch','Epochs run','Selected score','Margin','Trong margin','Train hours','GPU kWh'],[
      [r['window'],f"{r['train_rows']:,}",f"{r['validation_rows']:,}",f"{r['test_rows']:,}",r['best_epoch'],r['epochs_run'],fmt(sel.loc[r['window'],'best_score']),fmt(sel.loc[r['window'],'selection_margin']),int(sel.loc[r['window'],'n_checkpoints_within_margin']),fmt(r['train_seconds']/3600,2),fmt(r['energy_gpu_estimated_kwh'],4)] for r in run_records])
    doc.add_paragraph('W3 selects epoch 1 and stops after epoch 6; the mean validation Macro-F1 drops at epochs 2–3 and recovers at epoch 5. This is fluctuation within a single run; it is not enough to attribute a cause to the optimizer or to claim that the model is less stable across all seeds.')
    doc.add_heading('2.1 Check of primary_risk_set for CQ V0',2)
    doc.add_paragraph('The CQ view column is assigned F.lit(1); it is not computed from labels or cutoffs. The wide imputer actually keeps the column without this suffix; the V0 layout uses both the column and the missing mask. The audit scans all values in the 18 input files and checks the SHA-256 of each file against the upload receipt. The value in the input tensor is 0 and the mask is 0 on every scanned row.')
    table(doc,['Window','Input','Rows','Value after preprocessing','Missing mask'],[
      [x['window'],x['split'],f"{x['primary_risk_set']['rows']:,}",str(x['primary_risk_set']['values']),str(x['missing_mask']['values'])] for x in risk_audit['files']])
    doc.add_paragraph('The conclusion applies only to CQ V0 of this release and the inputs checked; it is not extended to the phase-dependent risk-set variables of LO or to V1–V16. The selection of samples after the label join and the availability of the catalog/calendar columns are separate questions.')
    doc.add_heading('3. Main metrics — separately for each window, split and phase',1)
    table(doc,['W','Split','P','N','AccTEMPO M3','Macro-F1','Balanced acc.','S_perf','S_san+ v1'],[
      [r.window_id,r.eval_split,r.phase_id,f'{int(r.n_eval_samples):,}',fmt(r.acctempo_m3),fmt(r.macro_f1),fmt(r.balanced_acc),fmt(r.s_perf),fmt(r.s_san_plus)] for r in sanity.itertuples(index=False)])
    doc.add_heading('4. Six sanity components',1)
    doc.add_paragraph('s_leak is fit once on the real TRAIN of the parent V0 for each window and evaluated on the real set; s_eff uses the parent model input. S_san+ v1 is the data quality measure; s_cal / S_san+ v2 is a sensitivity analysis.')
    table(doc,['W','Split','P','s_nan','s_maj_jsd','s_ent','s_drift','s_eff','s_leak','S_san+'],[
      [r.window_id,r.eval_split,r.phase_id,fmt(r.s_nan),fmt(r.s_maj_jsd),fmt(r.s_ent),fmt(r.s_drift),fmt(r.s_eff),fmt(r.s_leak),fmt(r.s_san_plus)] for r in sanity.itertuples(index=False)])
    doc.add_heading('5. Per-class recall, support and confidence intervals',1)
    doc.add_paragraph('The 95% CI of recall uses 2,000 repetitions with the method stratified_binomial_equivalent_v1 recorded in the audit. The small-support flag uses a threshold of 400. Class order: warning, average, good.')
    table(doc,['W','Split','P','Class','Support','Recall','CI low','CI cao','Precision','F1','Small'],[
      [r.window_id,r.eval_split,r.phase_id,r.class_code,f'{int(r.n_support):,}',fmt(r.recall),fmt(r.ci_lower),fmt(r.ci_upper),fmt(r.precision),fmt(r.f1),int(r.small_support_flag)] for r in class_ci.itertuples(index=False)])
    doc.add_heading('6. Comparison with recurrent V0 — AccTEMPO M3',1)
    doc.add_paragraph('The four recurrent families are the R4 facts for seed 42; compared at the same W/split/P and V0. This is a description across results that have different static layouts and runners; it is not a controlled ablation.')
    table(doc,['W','Split','P','PatchTST 11','RNN','LSTM','GRU','BiLSTM'],[
      [r.window_id,r.eval_split,r.phase_id,fmt(r.PATCHTST_current),fmt(r.RNN),fmt(r.LSTM),fmt(r.GRU),fmt(r.BILSTM)] for r in paired.itertuples(index=False)])
    doc.add_heading('7. Comparison with the old PatchTST V0',1)
    doc.add_paragraph('The old pilot has timeline_source and a different runner; the three old cells are not merged into the new-layout grid. The W1 one-epoch replay gave a different layout hash and different epoch-1 values for the three metrics compared with the old pilot, so it does not prove that the two layouts are equivalent. When the new V0 run is compared with the one-epoch replay, the layout hash, contract and three epoch-1 metrics match bit-for-bit; this check does not replace a replay of all predictions or a comparison of the old and new loops.')
    table(doc,['W','Split','P','New AccTEMPO','Old AccTEMPO','New Macro-F1','Old Macro-F1','New BA','Old BA'],[
      [r.window_id,r.eval_split,r.phase_id,fmt(r.acctempo_m3),fmt(r.pilot_acctempo),fmt(r.macro_f1),fmt(r.pilot_macro_f1),fmt(r.balanced_acc),fmt(r.pilot_balanced_acc)] for r in pilot_compare.itertuples(index=False)])
    doc.add_heading('8. STRICT and OVERLAP',1)
    doc.add_paragraph('The two slices only describe the evaluation sets; they do not replace the ALL cohort or the checkpoint selection rule. The N and per-class support in the audit need to be consulted when interpreting small slices.')
    filtered=slices[slices['slice'].isin(['STRICT','OVERLAP'])]
    table(doc,['W','Split','P','Slice','N','Number of classes','Macro-F1','Balanced acc.','AccTEMPO'],[
      [r.window_id,r.eval_split,r.phase_id,r.slice,f'{int(r.n_eval_samples):,}',int(r.ev_n_classes_present),fmt(r.macro_f1),fmt(r.balanced_acc),fmt(r.acctempo_m3)] for r in filtered.itertuples(index=False)])
    doc.add_heading('9. Validation history per epoch',1)
    table(doc,['W','Epoch','Train CE','VALID Macro-F1 TB','VALID CE TB','Train seconds','Final LR'],[
      [r.window_id,int(r.epoch),fmt(r.train_cross_entropy_mean_p1_p4),fmt(r.validation_macro_f1_mean_p1_p4),fmt(r.validation_cross_entropy_mean_p1_p4),fmt(r.train_seconds,1),fmt(r.learning_rate_end,4)] for r in history.itertuples(index=False)])
    doc.add_heading('10. Sources and limitations',1)
    doc.add_paragraph('Run source: CQ/resuilt/cq_patchtst_v0_current_seed42_r21; audit: CQ/resuilt/cq_patchtst_v0_current_seed42_r21_audit; recurrent R4: Jobs/CQ/organized_moved_20261029/L2_facts/fact_exports/cq_recurrent_allfamilies_grid_r4_20261023. The accompanying CSV tables are generated from the same data; the receipt has verified the hashes of the three downloaded manifests.')
    doc.add_paragraph('The audit has 24 sanity rows, 72 per-class rows, 216 bootstrap intervals, 72 slices and three checkpoint selection rows; there are no NaN/Inf predictions in the audit. Evidence for primary_risk_set: CQ/resuilt/cq_primary_risk_set_audit_20261031/audit.json. The availability of the other static columns and the provenance need to be reviewed before opening the grid; the hash of the historical CQ baseline runner does not currently match the Git history, so it is not used to conclude by itself that the old and new loops are equivalent.')
    doc.save(DOC)
    print(json.dumps({'report':str(DOC),'tables':str(OUT),'runs':3,'sanity':len(sanity),'per_class':len(class_ci),'bootstrap':len(boot),'recurrent_comparisons':len(paired),'slices':len(filtered),'max_probability_error':float(sanity.probability_sum_max_abs_error.max())},ensure_ascii=False,indent=2))

if __name__ == '__main__': main()
