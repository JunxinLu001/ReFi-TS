"""
aggregate.py — compute mean metrics across all per-file results saved by run_all.sh

Usage:
    python aggregate.py --output_dir results
"""
import argparse
import os
import pandas as pd
import numpy as np


def aggregate(output_dir: str):
    summary_path = os.path.join(output_dir, "summary_metrics.csv")
    scores_dir   = os.path.join(output_dir, "Filewise_scores")

    # ── Option A: use the running summary_metrics.csv (written per file) ──
    if os.path.exists(summary_path):
        df = pd.read_csv(summary_path)
        # Drop any leftover AVERAGE rows from previous runs
        df = df[df['file'] != 'AVERAGE'].copy()
    else:
        # ── Option B: reconstruct from per-file score CSVs ──────────────
        # (only has anomaly scores, not metrics — skip if A is unavailable)
        print(f"[aggregate] {summary_path} not found; nothing to aggregate.")
        return

    if df.empty:
        print("[aggregate] summary_metrics.csv has no data rows.")
        return

    metric_cols = ['AUC-ROC', 'AUC-PR', 'VUS-PR', 'VUS-ROC', 'BestF1', 'RangeF1']
    means = df[metric_cols].mean()

    avg_params = df['Params'].mean() if 'Params' in df.columns else None
    avg_runtime = df['RunTime'].mean() if 'RunTime' in df.columns else None

    print("\n===== ReFi-TS Aggregated Results =====")
    for col in metric_cols:
        print(f"  {col:<10}: {means[col]:.4f}")
    if avg_params is not None:
        print(f"  {'Params':<10}: {avg_params:,.0f} ({avg_params/1e6:.3f}M)")
    if avg_runtime is not None:
        print(f"  {'RunTime':<10}: {avg_runtime:.4f}s")
    print(f"  Files     : {len(df)}")

    # Per-category breakdown
    if 'Category' in df.columns:
        print("\n── Per-Category ──")
        cat_df = (
            df.groupby('Category')[metric_cols]
            .agg(['mean', 'count'])
        )
        # Flatten multi-level columns for display
        for cat, row in df.groupby('Category'):
            n = len(row)
            vals = " ".join(f"{c}={row[c].mean():.4f}" for c in metric_cols)
            print(f"  {cat} (n={n}): {vals}")

    # Save final summary with AVERAGE row appended
    avg_row = {'file': 'AVERAGE', 'Category': 'ALL'}
    avg_row.update({c: float(means[c]) for c in metric_cols})
    if avg_params is not None:
        avg_row['Params'] = float(avg_params)
    if avg_runtime is not None:
        avg_row['RunTime'] = float(avg_runtime)
    out_df = pd.concat([df, pd.DataFrame([avg_row])], ignore_index=True)
    out_df.to_csv(summary_path, index=False)
    print(f"\n[aggregate] Saved final summary to {summary_path}")

    # Save categorical CSV
    if 'Category' in df.columns:
        cat_summary = (
            df.groupby('Category')
            .agg(N=('file', 'count'), **{c: (c, 'mean') for c in metric_cols})
            .reset_index()
        )
        cat_path = os.path.join(output_dir, "categorical_metrics.csv")
        cat_summary.to_csv(cat_path, index=False)
        print(f"[aggregate] Saved categorical summary to {cat_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aggregate ReFi-TS per-file results")
    parser.add_argument('--output_dir', type=str, required=True,
                        help='output_dir used when running main.py')
    args = parser.parse_args()
    aggregate(args.output_dir)
