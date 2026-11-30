import argparse
import glob
import os

import numpy as np
import pandas as pd


def _read_many(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        return pd.DataFrame()
    frames = []
    for f in files:
        try:
            df = pd.read_csv(f)
            if len(df):
                frames.append(df)
        except Exception as exc:
            print(f"[warn] failed to read {f}: {exc}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def aggregate_metrics(output_dir):
    df = _read_many(os.path.join(output_dir, "EvidenceMetrics", "*_metrics.csv"))
    if df.empty:
        print("[aggregate] no evidence metric files found")
        return

    df.to_csv(os.path.join(output_dir, "evidence_metrics_all.csv"), index=False)
    metric_cols = ["AUC-ROC", "AUC-PR", "VUS-PR", "VUS-ROC", "BestF1", "RangeF1"]
    overall = (
        df.groupby(["Representation", "ScoreType"], dropna=False)[metric_cols]
          .mean(numeric_only=True)
          .reset_index()
    )
    overall.insert(0, "Scope", "OVERALL")
    overall.to_csv(os.path.join(output_dir, "evidence_metrics_overall.csv"), index=False)

    by_cat = (
        df.groupby(["Category", "Representation", "ScoreType"], dropna=False)[metric_cols]
          .mean(numeric_only=True)
          .reset_index()
    )
    by_cat.to_csv(os.path.join(output_dir, "evidence_metrics_by_category.csv"), index=False)

    print("\n===== Evidence metrics: OVERALL =====")
    print(overall.to_string(index=False))


def _summarize_analysis_group(g):
    out = {}
    # Sum actual counts across files, then recompute rates. This is more meaningful
    # than averaging per-file rates when file lengths differ.
    count_cols = [c for c in g.columns if c.endswith("_count") or c in ("n_anomaly", "n_points")]
    for c in count_cols:
        out[c] = float(pd.to_numeric(g[c], errors="coerce").fillna(0).sum())

    n_anom = max(1.0, out.get("n_anomaly", 0.0))
    for branch in ["appearance", "global", "local"]:
        c = out.get(f"strongest_{branch}_count", 0.0)
        out[f"strongest_{branch}_rate"] = c / n_anom

    for name in ["none", "A_only", "G_only", "AG", "L_only", "AL", "GL", "AGL"]:
        c = out.get(f"anom_{name}_count", 0.0)
        out[f"anom_{name}_rate"] = c / n_anom

    for b in ["A", "G", "L"]:
        tp = out.get(f"{b}_tp_count", 0.0)
        pred = max(1.0, out.get(f"{b}_pred_count", 0.0))
        out[f"{b}_recall_at_evidence_threshold"] = tp / n_anom
        out[f"{b}_precision_at_evidence_threshold"] = tp / pred

    # Patch discrimination metrics: macro mean across files.
    for c in [
        "Patch-AUROC-A", "Patch-AUPRC-A",
        "Patch-AUROC-G", "Patch-AUPRC-G",
        "Patch-AUROC-L", "Patch-AUPRC-L",
    ]:
        if c in g.columns:
            out[c] = float(pd.to_numeric(g[c], errors="coerce").mean())

    if "threshold" in g.columns:
        out["threshold"] = float(pd.to_numeric(g["threshold"], errors="coerce").mean())
    out["n_files"] = int(g["file"].nunique()) if "file" in g.columns else len(g)
    return pd.Series(out)


def aggregate_analysis(output_dir):
    df = _read_many(os.path.join(output_dir, "EvidenceAnalysis", "*_analysis.csv"))
    if df.empty:
        print("[aggregate] no evidence analysis files found")
        return

    df.to_csv(os.path.join(output_dir, "evidence_analysis_all.csv"), index=False)

    overall_rows = []
    for level, g in df.groupby("level", dropna=False):
        row = {"level": level}
        row.update(_summarize_analysis_group(g).to_dict())
        overall_rows.append(row)
    overall = pd.DataFrame(overall_rows)
    overall.to_csv(os.path.join(output_dir, "evidence_analysis_overall.csv"), index=False)

    by_cat_rows = []
    for (category, level), g in df.groupby(["Category", "level"], dropna=False):
        row = {"Category": category, "level": level}
        row.update(_summarize_analysis_group(g).to_dict())
        by_cat_rows.append(row)
    by_cat = pd.DataFrame(by_cat_rows)
    by_cat.to_csv(os.path.join(output_dir, "evidence_analysis_by_category.csv"), index=False)

    print("\n===== Complementarity analysis: OVERALL =====")
    cols = [c for c in [
        "level", "n_files", "n_anomaly",
        "strongest_appearance_rate", "strongest_global_rate", "strongest_local_rate",
        "anom_A_only_rate", "anom_G_only_rate", "anom_L_only_rate", "anom_AGL_rate"
    ] if c in overall.columns]
    print(overall[cols].to_string(index=False))


def aggregate_calibration(output_dir):
    df = _read_many(os.path.join(output_dir, "Calibration", "*_calibration.csv"))
    if df.empty:
        return
    df.to_csv(os.path.join(output_dir, "calibration_all.csv"), index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    aggregate_metrics(args.output_dir)
    aggregate_analysis(args.output_dir)
    aggregate_calibration(args.output_dir)
