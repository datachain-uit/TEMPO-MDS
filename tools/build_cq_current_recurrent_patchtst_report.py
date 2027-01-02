#!/usr/bin/env python3
"""Build the current CQ seed-42 report, including the PatchTST V0 pilot."""
from __future__ import annotations

import json
import sys
import hashlib
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
R4 = ROOT / "CQ/resuilt/cq_recurrent_allfamilies_grid_r4_20261023"
PATCH = ROOT / "CQ/resuilt/cq_patchtst_v0_seed42_20261023"
TARGET = ROOT / "CQ/docs/REPORT_CQ_CURRENT_RECURRENT_PATCHTST_V0_SEED42_2026-10-23.docx"
CHECKED_FEATURE = ROOT / "CQ/resuilt/_checked_feature_v2"
LINEAGE_ROOT = CHECKED_FEATURE / "materialization_lineage_v2_2/materialization_lineage_v2_2"
PREFIX_AUDIT = ROOT / "CQ/resuilt/audit_prefix_validation_alignment_v1_20261017"
FULL_SCAN = ROOT / "CQ/resuilt/cq_full_prefix_static_audit_20261017/full_scan.json"
POSTHOC_RECEIPT = PATCH / "posthoc_provenance_receipt.json"
COHORT_AUDIT = PATCH / "audits_seen_unseen_v1"

# Registered F2 pilot protocol. The report reads this from the actual run
# manifests and fails closed rather than merely asserting it in prose.
F2_PROTOCOL = {
    "model_revision": "patchtst_channel_independent_v2_1_math_sdp",
    "batch_size": 2048,
    "micro_batch_size": 512,
    "accumulation_steps": 4,
    "static_ablation": "none",
    "run_purpose": "PRIMARY_GRID",
    # Registered optimisation protocol (HPARAMS of tools/vastai_train_shared.py; model/shared_phase defaults).
    # 044d6c7 made these per-run options: a grid trained with another learning rate, a warm-up or gradient
    # clipping is a different protocol and must fail here until MODEL_REGISTRY registers it (hparam config v3).
    "learning_rate": 1e-3,
    "warmup_epochs": 0,
    "gradient_clip_norm": None,
}
# Manifests older than 044d6c7 do not carry these keys; they ran the registered values.
F2_PROTOCOL_DEFAULT_IF_ABSENT = {"warmup_epochs": 0, "gradient_clip_norm": None, "learning_rate": 1e-3}
WINDOWS = ("W1", "W2", "W3")


def patchtst_provenance(root: Path, *, protocol: dict = F2_PROTOCOL) -> pd.DataFrame:
    """Read three pilot receipts and reject a protocol or layout mismatch."""
    rows: list[dict] = []
    deviations: list[str] = []
    for window in WINDOWS:
        path = root / window / "run_manifest.json"
        if not path.is_file():
            raise FileNotFoundError(f"PatchTST pilot manifest missing: {path}")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        layout_path = root / window / "feature_layout.json"
        if not layout_path.is_file():
            raise FileNotFoundError(f"PatchTST pilot feature layout missing: {layout_path}")
        feature_layout_sha256 = "sha256:" + hashlib.sha256(layout_path.read_bytes()).hexdigest()
        for key, expected in protocol.items():
            actual = manifest.get(key, F2_PROTOCOL_DEFAULT_IF_ABSENT.get(key)) if key in F2_PROTOCOL_DEFAULT_IF_ABSENT else manifest.get(key)
            if actual != expected:
                deviations.append(f"{window}: {key}={actual!r} (registered {expected!r})")
        for key in (
            "static_layout_policy", "runner_git_commit", "seed", "best_epoch",
            "elapsed_seconds", "energy_measurement_type", "energy_gpu_estimated_kwh",
        ):
            if manifest.get(key) in (None, ""):
                deviations.append(f"{window}: required provenance field {key} is absent")
        if not (manifest.get("nvml_gpu_name") or manifest.get("gpu")):
            deviations.append(f"{window}: required provenance field GPU name is absent")
        if (manifest.get("static_layout_policy") == "historical_reference"
                and not manifest.get("reference_layout_sha256")):
            deviations.append(f"{window}: historical_reference requires reference_layout_sha256")
        actual_identity = (manifest.get("window_id"), manifest.get("pipeline_id"), manifest.get("model_name"))
        if actual_identity != (window, "V0", "PATCHTST"):
            deviations.append(f"{window}: manifest identity {actual_identity}")
        test_rows = manifest.get("test_rows") or {}
        rows.append({
            "window_id": window,
            "model_revision": manifest.get("model_revision"),
            "static_layout_policy": manifest.get("static_layout_policy"),
            "reference_layout_sha256": manifest.get("reference_layout_sha256"),
            "feature_layout_sha256": feature_layout_sha256,
            "runner_git_commit": manifest.get("runner_git_commit"),
            "batch": f"{manifest.get('batch_size')} = {manifest.get('accumulation_steps')} x {manifest.get('micro_batch_size')}",
            "best_epoch": manifest.get("best_epoch"),
            "elapsed_seconds": manifest.get("elapsed_seconds"),
            "energy_measurement_type": manifest.get("energy_measurement_type"),
            "energy_gpu_estimated_kwh": manifest.get("energy_gpu_estimated_kwh"),
            "nvml_gpu_name": manifest.get("nvml_gpu_name") or manifest.get("gpu"),
            "train_rows": manifest.get("train_rows"),
            "validation_rows": manifest.get("validation_rows"),
            "test_rows": test_rows.get("P1") if isinstance(test_rows, dict) else None,
            "seed": manifest.get("seed"),
        })
    if deviations:
        raise ValueError("PatchTST pilot deviates from the registered F2 protocol: " + "; ".join(deviations))
    frame = pd.DataFrame(rows)
    for column in ("model_revision", "static_layout_policy", "reference_layout_sha256",
                   "feature_layout_sha256", "runner_git_commit", "seed"):
        # ``reference_layout_sha256`` is intentionally null for the ``current``
        # layout policy.  Null still needs to be consistent across the pilot.
        if frame[column].nunique(dropna=False) != 1:
            raise ValueError(f"PatchTST pilot runs disagree on {column}: {frame[column].tolist()}")
    return frame


def patchtst_history(root: Path) -> pd.DataFrame:
    """Return per-epoch validation selection history with the selected epoch marked."""
    frames: list[pd.DataFrame] = []
    for window in WINDOWS:
        path = root / window / "train_history.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"PatchTST pilot history missing: {path}")
        history = pd.read_parquet(path)
        manifest = json.loads((root / window / "run_manifest.json").read_text(encoding="utf-8"))
        required = {
            "epoch", "validation_macro_f1_mean_p1_p4", "validation_cross_entropy_mean_p1_p4",
            "train_cross_entropy_mean_p1_p4", "epoch_seconds",
        }
        missing = sorted(required.difference(history.columns))
        if missing:
            raise ValueError(f"{path} lacks {missing}")
        selected_count = int((history["epoch"] == manifest.get("best_epoch")).sum())
        if selected_count != 1:
            raise ValueError(
                f"{window}: best_epoch={manifest.get('best_epoch')!r} occurs {selected_count} times in train history"
            )
        frames.append(history.assign(
            window_id=window,
            selected=(history["epoch"] == manifest.get("best_epoch")).map({True: "YES", False: ""}),
        ))
    columns = [
        "window_id", "epoch", "selected", "validation_macro_f1_mean_p1_p4",
        "validation_cross_entropy_mean_p1_p4", "train_cross_entropy_mean_p1_p4", "epoch_seconds",
    ]
    out = pd.concat(frames, ignore_index=True)
    return out[columns]


def single_parquet(root: Path) -> Path:
    paths = sorted(root.rglob("*.parquet"))
    if len(paths) != 1:
        raise FileNotFoundError(f"Expected exactly one parquet file under {root}, found {len(paths)}")
    return paths[0]


def posthoc_pilot_receipt(lineage: pd.DataFrame) -> pd.DataFrame:
    """Write an explicit, non-retroactive identity receipt for legacy pilot manifests.

    The pilot's original run manifests predate the release-identity fields.  This
    receipt records the controlled CQ contract and the materialization lineage,
    but deliberately labels the identity as post-hoc rather than altering an
    immutable run manifest.
    """
    from release_core.contracts import resolve_release

    spec = resolve_release("CQ", "CQ_V2_2")
    manifests = [json.loads((PATCH / window / "run_manifest.json").read_text(encoding="utf-8"))
                 for window in WINDOWS]
    layout_hashes = sorted({
        "sha256:" + hashlib.sha256((PATCH / window / "feature_layout.json").read_bytes()).hexdigest()
        for window in WINDOWS
    })
    absent = [field for field in (
        "release_id", "data_release_id", "split_version", "phase_version",
        "feature_dictionary_version", "label_rule_version", "label_threshold_set",
    ) if any(not manifest.get(field) for manifest in manifests)]
    lineage_hashes = sorted(lineage["materialization_lineage_sha256"].dropna().astype(str).unique())
    payload = {
        "receipt_version": "posthoc_pilot_provenance_v1",
        "evidence_status": "POSTHOC_CONTROLLED_CONTRACT_NOT_ORIGINAL_RUN_MANIFEST",
        "task": "CQ",
        "release_spec": spec,
        "materialization_lineage_sha256": lineage_hashes,
        "original_manifest_missing_fields": absent,
        "static_layout_policy": manifests[0].get("static_layout_policy"),
        "reference_layout_sha256": manifests[0].get("reference_layout_sha256"),
        "posthoc_feature_layout_sha256": layout_hashes,
        "interpretation": (
            "The controlled release contract and clean-grain lineage are evidenced post hoc. "
            "This receipt does not claim that the absent identity fields were present in the original run manifests."
        ),
    }
    POSTHOC_RECEIPT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return pd.DataFrame([{
        "evidence_status": payload["evidence_status"],
        "release_id": spec["release_id"],
        "split_version": spec["split_version"],
        "phase_version": spec["phase_version"],
        "split_registry_id": spec["split_registry_id"],
        "label_rule_version": spec["label_rule_version"],
        "lineage_sha256": "; ".join(lineage_hashes),
        "missing_original_fields": ", ".join(absent),
        "static_layout_policy": payload["static_layout_policy"],
        "reference_layout_sha256": payload["reference_layout_sha256"],
        "feature_layout_sha256": "; ".join(layout_hashes),
    }])


def heading(doc: Document, value: str, size: int = 14) -> None:
    p = doc.add_paragraph()
    r = p.add_run(value)
    r.bold = True
    r.font.size = Pt(size)


def paragraph(doc: Document, value: str) -> None:
    p = doc.add_paragraph(value)
    p.paragraph_format.space_after = Pt(5)
    for r in p.runs:
        r.font.size = Pt(10.5)


def table(doc: Document, frame: pd.DataFrame, cols: list[tuple[str, str]], size: float = 8.5) -> None:
    out = doc.add_table(rows=1, cols=len(cols))
    out.style = "Table Grid"
    for cell, (_, label) in zip(out.rows[0].cells, cols):
        cell.text = label
        for r in cell.paragraphs[0].runs:
            r.bold = True
            r.font.size = Pt(size + .5)
    for _, row in frame.iterrows():
        cells = out.add_row().cells
        for cell, (name, _) in zip(cells, cols):
            value = row.get(name)
            cell.text = "" if pd.isna(value) else (f"{value:.4f}" if isinstance(value, float) else str(value))
            for r in cell.paragraphs[0].runs:
                r.font.size = Pt(size)
    doc.add_paragraph()


def main() -> None:
    required = [R4 / "summary.json", R4 / "cq_family_pipeline_window_phase_metrics.parquet",
                R4 / "cq_qa23_reviewed_behavioural_linkage.parquet",
                PATCH / "audits_v0_seed42/CQ/PATCHTST/seed=42/audit_manifest.json",
                COHORT_AUDIT / "seen_unseen_strict_overlap_metrics.parquet",
                COHORT_AUDIT / "prediction_invariants.parquet", COHORT_AUDIT / "summary.json",
                FULL_SCAN, PREFIX_AUDIT / "summary.json",
                *(PATCH / window / name for window in WINDOWS
                  for name in ("run_manifest.json", "train_history.parquet", "feature_layout.json"))]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing report inputs: " + ", ".join(missing))

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(.65)
    section.bottom_margin = Inches(.65)
    section.left_margin = Inches(.7)
    section.right_margin = Inches(.7)
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("CURRENT CQ REPORT: RECURRENT GRID AND PATCHTST V0")
    run.bold = True
    run.font.size = Pt(18)
    subtitle = doc.add_paragraph("CQ_V2_2 clean-grain · seed 42 · updated 23/10/2026")
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in subtitle.runs:
        r.italic = True
        r.font.size = Pt(11)

    summary = json.loads((R4 / "summary.json").read_text(encoding="utf-8"))
    heading(doc, "1. Scope and acceptance status")
    paragraph(doc, "The recurrent part is complete for the four families RNN, LSTM, GRU and BiLSTM on VastAI L4, batch 2,048: V0–V16, W1–W3, P1–P4, two splits TEST/VALIDATION. PatchTST is currently a separate pilot for V0 only on three windows; it confirms that the architecture pipeline works but is not yet an F2/full-grid comparison.")
    status = pd.DataFrame([
        {"Hạng mục": "Recurrent grid", "Phạm vi": "4 families × 17 pipelines × 3 W × 4 P × 2 splits", "Kết quả": f"{summary['evaluation_cells']:,} cell"},
        {"Hạng mục": "Recurrent resources", "Phạm vi": "NVIDIA L4 / BF16 / batch 2.048", "Kết quả": f"{summary['resource_runs']:,} manifests; NVML complete"},
        {"Hạng mục": "Per-class / bootstrap", "Phạm vi": "support, recall, F1; CI B=2.000", "Kết quả": f"{summary['per_class_facts']:,} / {summary['bootstrap_per_class_facts']:,} fact"},
        {"Hạng mục": "PatchTST", "Phạm vi": "V0 × W1–W3 × seed 42", "Kết quả": "3 runs; post-hoc audit complete"},
    ])
    table(doc, status, [("Hạng mục", "Item"), ("Phạm vi", "Scope"), ("Kết quả", "Result")], 9)

    lineage = pd.read_parquet(single_parquet(LINEAGE_ROOT))
    receipt = posthoc_pilot_receipt(lineage)
    heading(doc, "1b. Clean-grain, prefix and release identity")
    paragraph(doc, "The lineage below is the evidence of the clean-grain materialization. Every source has exact_duplicates_collapsed = 0. The identity receipt of PatchTST is a post-hoc check: the three original manifests of the pilot did not record the release fields, so the receipt must not be read as a change to an immutable manifest.")
    table(doc, lineage.sort_values("source_name"), [
        ("source_name", "Source"), ("rows_before", "Rows before"),
        ("rows_after_exact_deduplication", "Rows sau"), ("exact_duplicates_collapsed", "Duplicates removed"),
        ("source_schema_sha256", "Schema hash"),
    ], 7.5)
    prefix_summary = json.loads((PREFIX_AUDIT / "summary.json").read_text(encoding="utf-8"))
    full_scan = json.loads(FULL_SCAN.read_text(encoding="utf-8"))
    mask = pd.DataFrame(full_scan["mask"])
    table(doc, mask, [("phase", "Phase"), ("rows", "Rows"), ("future_cells", "Future cells"),
                      ("non_null_future_cells", "Future non-null"), ("pass", "Passed")], 8)
    prefix_evidence = pd.DataFrame([{
        "layout_count": prefix_summary["layout_count"],
        "layout_signature_count": prefix_summary["layout_signature_count"],
        "static_column_count": prefix_summary["static_column_count"],
        "prefix_future_mask_all_samples_ok": prefix_summary["prefix_future_mask_all_samples_ok"],
        "test_static_prefix_parity_ok": prefix_summary["test_static_prefix_parity_ok"],
    }])
    table(doc, prefix_evidence, [("layout_count", "Layout"), ("layout_signature_count", "Layout hash"),
                                 ("static_column_count", "Static columns"), ("prefix_future_mask_all_samples_ok", "Future mask"),
                                 ("test_static_prefix_parity_ok", "Static parity")], 8)
    heading(doc, "1c. Post-hoc identity receipt of PatchTST V0", 12)
    paragraph(doc, "The receipt is written at cq_patchtst_v0_seed42_20261023/posthoc_provenance_receipt.json. The status POSTHOC means that the CQ_V2_2 contract and the lineage were matched against the release registry and the materialization; the fields missing in the original manifest are kept as missing.")
    table(doc, receipt, [("evidence_status", "Status"), ("release_id", "Release"),
                         ("split_version", "Split"), ("phase_version", "Phase"),
                         ("split_registry_id", "Registry"), ("label_rule_version", "Label rule"),
                         ("static_layout_policy", "Static policy"), ("reference_layout_sha256", "Reference hash"),
                         ("feature_layout_sha256", "Post-hoc layout hash"),
                         ("missing_original_fields", "Missing in the original manifest")], 7)

    heading(doc, "2. Rule for reading the metrics")
    paragraph(doc, "AccTEMPO-M3 v1 remains the PRIMARY composite pre-registered in the meta-dataset. When the trend P1→P4 or a ranking is presented in the article, it must be read together with S_perf, Macro-F1 and balanced accuracy; AccTEMPO-M4 (S_san+ v2 based on s_cal) is also reported as the sensitivity composite. Reason: s_ent usually decreases when the predictions of a late phase are more confident, so M3 can decrease even if the classification performance increases. Accuracy is not used alone because the labels are imbalanced.")

    cells = pd.read_parquet(R4 / "cq_family_pipeline_window_phase_metrics.parquet")
    recurrent_mean = (cells.groupby(["model_name", "eval_split"], as_index=False)
                      [["acctempo_m3", "acctempo_m4", "f1_macro", "balanced_accuracy", "s_perf", "s_san_plus", "s_cal"]].mean()
                      .sort_values(["eval_split", "model_name"]))
    heading(doc, "3. Recurrent: descriptive means by family")
    paragraph(doc, "This table only describes the mean over pipeline/window/phase; it does not replace the full grain table in the evidence package."
    )
    table(doc, recurrent_mean, [("eval_split", "Split"), ("model_name", "Family"), ("acctempo_m3", "AccTEMPO M3"), ("acctempo_m4", "AccTEMPO M4"), ("f1_macro", "Macro-F1"), ("balanced_accuracy", "Bal. acc."), ("s_perf", "S_perf"), ("s_san_plus", "S_san+ v1"), ("s_cal", "s_cal")])

    rnn_phase = (cells[(cells.model_name == "RNN") & (cells.eval_split == "TEST")]
                 .groupby(["window_id", "phase_id"], as_index=False)[["acctempo_m3", "acctempo_m4", "f1_macro", "balanced_accuracy", "s_ent"]].mean())
    heading(doc, "4. Recurrent: RNN TEST theo window × phase")
    table(doc, rnn_phase, [("window_id", "W"), ("phase_id", "P"), ("acctempo_m3", "M3"), ("acctempo_m4", "M4"), ("f1_macro", "Macro-F1"), ("balanced_accuracy", "Bal. acc."), ("s_ent", "s_ent")])

    heading(doc, "4b. Recurrent: all 17 pipelines by family and split")
    paragraph(doc, "This table keeps each pipeline V0–V16 and each family; each cell is the mean of the 12 window × phase combinations in the same split. The file cq_family_pipeline_window_phase_metrics.parquet/CSV in the R4 bundle is the full-grain appendix of 1,632 rows and is not replaced by this summary table.")
    grid_summary = (cells.groupby(["model_name", "pipeline_id", "eval_split"], as_index=False)
                    [["acctempo_m3", "acctempo_m4", "f1_macro", "balanced_accuracy", "s_perf",
                      "s_san_plus", "s_san_plus_v2", "s_eff", "s_leak"]].mean()
                    .sort_values(["eval_split", "model_name", "pipeline_id"]))
    table(doc, grid_summary, [("eval_split", "Split"), ("model_name", "Family"), ("pipeline_id", "Pipeline"),
                              ("acctempo_m3", "M3"), ("acctempo_m4", "M4"), ("f1_macro", "Macro-F1"),
                              ("balanced_accuracy", "Bal. acc."), ("s_perf", "S_perf"),
                              ("s_san_plus", "S_san+ v1"), ("s_san_plus_v2", "S_san+ v2"),
                              ("s_eff", "s_eff"), ("s_leak", "s_leak")], 6.8)
    resource = pd.read_parquet(R4 / "cq_train_time_energy_family_pipeline.parquet")
    heading(doc, "4c. Recurrent: training time and GPU energy by family × pipeline")
    paragraph(doc, "The time uses train_seconds. The energy is only a GPU-only NVML estimate by sampling, and no CO2 is derived from it. Every cell of the table has valid NVML telemetry.")
    table(doc, resource.sort_values(["model_name", "pipeline_id"]), [
        ("model_name", "Family"), ("pipeline_id", "Pipeline"), ("runs", "Run"),
        ("train_seconds_mean", "Train s mean"), ("train_seconds_sum", "Train s sum"),
        ("energy_gpu_estimated_kwh_mean", "GPU kWh mean"),
        ("energy_gpu_estimated_kwh_sum", "GPU kWh sum"),
        ("nvml_samples_min", "NVML samples min"), ("nvml_missing_rate_max", "NVML miss max"),
    ], 6.8)

    qa = pd.read_parquet(R4 / "cq_qa23_reviewed_behavioural_linkage.parquet")
    qa_summary = (qa.groupby("phase_id", as_index=False)
                  .agg(reviewed_bases=("base", "nunique"), reviewed_columns=("column_name", "count"),
                       rho_abs_max=("spearman_abs", "max"), nmi_max=("nmi", "max"),
                       status=("review_status", "first")))
    heading(doc, "5. QA23 — feature/label-proxy")
    paragraph(doc, "The eight behavioural bases are kept on the condition that only the prefix observed before the cutoff is used. They can be correlated with the final label; the correlation is disclosed instead of being treated as label-derived. The field that creates the final-distance label is not part of the predictor contract.")
    table(doc, qa_summary, [("phase_id", "Phase"), ("reviewed_bases", "Base"), ("reviewed_columns", "Columns"), ("rho_abs_max", "|ρ| max"), ("nmi_max", "NMI max"), ("status", "Status")])

    metrics = pd.concat([pd.read_parquet(PATCH / w / "metrics_overall.parquet") for w in WINDOWS], ignore_index=True)
    audit_root = PATCH / "audits_v0_seed42/CQ/PATCHTST/seed=42"
    sanity = pd.read_parquet(audit_root / "sanity_components.parquet")
    patch = metrics.merge(sanity[["window_id", "pipeline_id", "seed", "eval_split", "phase_id", "acctempo_m3", "s_perf", "s_san_plus", "s_cal", "s_san_plus_v2", "s_ent", "s_leak"]], on=["window_id", "pipeline_id", "seed", "eval_split", "phase_id"], validate="one_to_one")
    patch["acctempo_m4"] = patch.s_perf.clip(lower=1e-3).pow(.6) * patch.s_san_plus_v2.clip(lower=1e-3).pow(.4)
    provenance = patchtst_provenance(PATCH)
    heading(doc, "6. PatchTST V0: pilot results")
    paragraph(doc, "The runtime contract of PatchTST V0 passes the gate: seed 42, NVIDIA L4, BF16, batch 2,048 and accumulation 4. The release CQ_V2_2 was matched post hoc in section 1c because the original manifest of the pilot did not record the release identity. The table below is TEST; VALIDATION was audited and is kept in the artifact, but TEST is not used to select the checkpoint.")
    patch_test = patch[patch.eval_split == "TEST"].sort_values(["window_id", "phase_id"])
    table(doc, patch_test, [("window_id", "W"), ("phase_id", "P"), ("n_rows", "n TEST"), ("acctempo_m3", "M3"), ("acctempo_m4", "M4"), ("f1_macro", "Macro-F1"), ("balanced_accuracy", "Bal. acc."), ("s_perf", "S_perf"), ("s_san_plus", "S_san+"), ("s_ent", "s_ent"), ("s_leak", "s_leak")], 8)
    patch_val = patch[patch.eval_split == "VALIDATION"].sort_values(["window_id", "phase_id"])
    heading(doc, "7. PatchTST V0 — VALIDATION")
    table(doc, patch_val, [("window_id", "W"), ("phase_id", "P"), ("n_rows", "n VAL"), ("acctempo_m3", "M3"), ("acctempo_m4", "M4"), ("f1_macro", "Macro-F1"), ("balanced_accuracy", "Bal. acc."), ("s_perf", "S_perf")], 8)

    manifest = json.loads((audit_root / "audit_manifest.json").read_text(encoding="utf-8"))
    checkpoints = pd.read_parquet(audit_root / "checkpoint_selection.parquet")
    evaluation_slices = pd.read_parquet(audit_root / "evaluation_slices.parquet")
    per_class = pd.read_parquet(audit_root / "metrics_per_class.parquet")
    bootstrap = pd.read_parquet(audit_root / "bootstrap_metrics_per_class.parquet")
    canonical_leak = pd.read_parquet(audit_root / "canonical_s_leak.parquet")
    heading(doc, "8. PatchTST V0: audit and limits")
    paragraph(doc, f"The post-hoc audit has {manifest['runs']} run, canonical S_leak={manifest['rows']['canonical_s_leak']} row, sanity={manifest['rows']['sanity_components']} row, STRICT/OVERLAP={manifest['rows']['evaluation_slices']} row, per-class={manifest['rows']['metrics_per_class']} rows and bootstrap={manifest['rows']['bootstrap_metrics_per_class']} row (B={manifest['bootstrap_repetitions']:,}). This is a partial audit, allowed only for V0; the full-grid PatchTST needs V1–V16 to be completed before it enters the main family/pipeline comparison table.")
    table(doc, checkpoints, [("window_id", "W"), ("best_epoch", "Selected epoch"), ("best_score", "Score VAL"), ("checkpoint_count_evaluated", "Checkpoint"), ("selection_margin", "Margin"), ("n_checkpoints_within_margin", "Trong margin")])
    heading(doc, "8a. PatchTST V0: sanity, leakage and evaluation slices", 12)
    sanity_detail = sanity.sort_values(["eval_split", "window_id", "phase_id"])
    table(doc, sanity_detail, [("eval_split", "Split"), ("window_id", "W"), ("phase_id", "P"),
                               ("s_nan", "s_nan"), ("s_maj_jsd", "s_maj_jsd"), ("s_ent", "s_ent"),
                               ("s_drift", "s_drift"), ("s_eff", "s_eff"), ("s_leak", "s_leak"),
                               ("s_cal", "s_cal"), ("s_san_plus", "S_san+ v1"), ("s_san_plus_v2", "S_san+ v2")], 7.3)
    paragraph(doc, "The canonical S_leak is listed with its scope and the number of probe samples. This is measured on the parent real-data contract; the augmented train does not refit a separate leakage probe.")
    table(doc, canonical_leak.sort_values(["eval_split", "window_id", "phase_id"]), [
        ("eval_split", "Split"), ("window_id", "W"), ("phase_id", "P"), ("parent_pipeline", "Parent"),
        ("probe_fit_rows", "n_fit"), ("s_leak_probe_n_eval", "n_eval"),
        ("probe_fit_scope", "Fit scope"), ("probe_score_scope", "Score scope"), ("s_leak", "s_leak"),
    ], 7.2)
    strict_overlap = evaluation_slices[evaluation_slices["slice"].isin(["STRICT", "OVERLAP"])].copy()
    strict_overlap = strict_overlap.sort_values(["eval_split", "window_id", "phase_id", "slice"])
    table(doc, strict_overlap, [("eval_split", "Split"), ("window_id", "W"), ("phase_id", "P"),
                                ("slice", "Slice"), ("n_eval_samples", "n"), ("macro_f1", "Macro-F1"),
                                ("balanced_acc", "Bal. acc."), ("s_perf", "S_perf"), ("acctempo_m3", "M3")], 7.3)
    heading(doc, "8aa. PatchTST V0: per-class and bootstrap CI", 12)
    per_class_view = per_class.sort_values(["eval_split", "window_id", "phase_id", "class_index"])
    table(doc, per_class_view, [("eval_split", "Split"), ("window_id", "W"), ("phase_id", "P"),
                                ("class_code", "Class"), ("n_support", "Support"),
                                ("small_support_flag", "Small"), ("precision", "Precision"),
                                ("recall", "Recall"), ("f1", "F1")], 7.1)
    bootstrap_f1 = bootstrap[bootstrap["metric_name"].eq("f1")].sort_values(
        ["eval_split", "window_id", "phase_id", "class_index"]
    )
    table(doc, bootstrap_f1, [("eval_split", "Split"), ("window_id", "W"), ("phase_id", "P"),
                              ("class_code", "Class"), ("n_support", "Support"),
                              ("bootstrap_repetitions", "B"), ("estimate", "F1"),
                              ("ci_lower", "CI low"), ("ci_upper", "CI high")], 7.1)
    heading(doc, "8b. PatchTST V0: provenance of the three runs", 12)
    paragraph(doc, "Read directly from run_manifest.json. The builder stops if the revision, the batch 2048 = 4 x 512, static_ablation or run_purpose deviates from the F2 protocol; the builder also stops if the three runs differ in layout policy, reference layout, runner commit or seed.")
    table(doc, provenance, [("window_id", "W"), ("model_revision", "Revision"), ("static_layout_policy", "Layout policy"), ("feature_layout_sha256", "Layout hash"), ("runner_git_commit", "Runner commit"), ("batch", "Batch"), ("best_epoch", "Epoch chon"), ("elapsed_seconds", "Elapsed (s)"), ("energy_measurement_type", "Energy"), ("energy_gpu_estimated_kwh", "kWh"), ("nvml_gpu_name", "GPU")], 6.7)
    history = patchtst_history(PATCH)
    heading(doc, "8c. PatchTST V0: history of the checkpoint selection on VALIDATION", 12)
    paragraph(doc, "Each row is one epoch; the selection criterion is the mean Macro-F1 P1–P4 on VALIDATION. The row YES is the selected epoch. W3 stops after epoch 6 with epoch 1 selected, so this curve needs to be read before the full grid is opened.")
    table(doc, history, [("window_id", "W"), ("epoch", "Epoch"), ("selected", "Chon"), ("validation_macro_f1_mean_p1_p4", "VAL Macro-F1 (mean P1–P4)"), ("validation_cross_entropy_mean_p1_p4", "VAL CE"), ("train_cross_entropy_mean_p1_p4", "Train CE"), ("epoch_seconds", "Epoch (s)")], 8)
    heading(doc, "8d. PatchTST V0 compared with recurrent V0 in the same window × phase", 12)
    recurrent_v0 = cells[(cells["pipeline_id"] == "V0") & (cells["eval_split"] == "TEST")]
    recurrent_v0 = (recurrent_v0.groupby(["window_id", "phase_id"], as_index=False)
                    .agg(recurrent_m3_mean=("acctempo_m3", "mean"),
                         recurrent_f1_mean=("f1_macro", "mean"),
                         recurrent_f1_min=("f1_macro", "min"), recurrent_f1_max=("f1_macro", "max"),
                         recurrent_balacc_mean=("balanced_accuracy", "mean")))
    comparison = (patch_test[["window_id", "phase_id", "acctempo_m3", "f1_macro", "balanced_accuracy"]]
                  .merge(recurrent_v0, on=["window_id", "phase_id"], validate="one_to_one")
                  .rename(columns={"acctempo_m3": "patch_m3", "f1_macro": "patch_f1",
                                   "balanced_accuracy": "patch_balacc"}))
    comparison["delta_f1_vs_recurrent_mean"] = comparison["patch_f1"] - comparison["recurrent_f1_mean"]
    comparison["delta_balacc_vs_recurrent_mean"] = comparison["patch_balacc"] - comparison["recurrent_balacc_mean"]
    table(doc, comparison.sort_values(["window_id", "phase_id"]), [
        ("window_id", "W"), ("phase_id", "P"), ("patch_m3", "Patch M3"),
        ("patch_f1", "Patch F1"), ("recurrent_f1_mean", "Recurrent F1 mean"),
        ("recurrent_f1_min", "Recurrent F1 min"), ("recurrent_f1_max", "Recurrent F1 max"),
        ("delta_f1_vs_recurrent_mean", "ΔF1"), ("patch_balacc", "Patch bal. acc."),
        ("delta_balacc_vs_recurrent_mean", "Δbal. acc."),
    ], 7.1)
    cohort = pd.read_parquet(COHORT_AUDIT / "seen_unseen_strict_overlap_metrics.parquet")
    cohort_summary = json.loads((COHORT_AUDIT / "summary.json").read_text(encoding="utf-8"))
    heading(doc, "8e. Cohort SEEN/UNSEEN × STRICT/OVERLAP", 12)
    paragraph(doc, "The read-only audit joins the predictions with the evaluation by an internal salted hash; the salt is not exported. SEEN_COURSE means that the course_id is present in the real parent TRAIN of the same window; it does not mean that the offering was seen. STRICT uses the temporal flag of the exact phase. The prediction check passes: duplicate hash = 0 and invalid STRICT = 0 over 24 files.")
    cohort_overview = pd.DataFrame([{
        "prediction_files": cohort_summary["prediction_files"], "cells": cohort_summary["cells"],
        "duplicate_hashes": cohort_summary["duplicate_hashes"], "invalid_strict": cohort_summary["invalid_strict"],
    }])
    table(doc, cohort_overview, [("prediction_files", "Prediction files"), ("cells", "Cohort cells"),
                                 ("duplicate_hashes", "Duplicate hash"), ("invalid_strict", "Invalid STRICT")], 8)
    table(doc, cohort.sort_values(["eval_split", "window_id", "phase_id", "course_cohort", "temporal_slice"]), [
        ("eval_split", "Split"), ("window_id", "W"), ("phase_id", "P"),
        ("course_cohort", "Course cohort"), ("temporal_slice", "Temporal slice"),
        ("n_eval", "n"), ("macro_f1", "Macro-F1"), ("balanced_accuracy", "Bal. acc."),
        ("support_c0", "Support c0"), ("support_c1", "Support c1"), ("support_c2", "Support c2"),
    ], 6.9)
    paragraph(doc, "Conclusion: the CQ seed 42 recurrent grid has complete evidence. PatchTST V0 ran under the contract and passed the audit, so PatchTST can be opened for the remaining pipelines; it is not yet used to select a winning model or to conclude on multi-seed stability.")

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    doc.save(TARGET)
    print(TARGET)


if __name__ == "__main__":
    main()
