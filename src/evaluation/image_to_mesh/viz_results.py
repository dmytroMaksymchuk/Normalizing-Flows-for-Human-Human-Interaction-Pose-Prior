import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def create_enhanced_visualizations(summary_csv_path=None, frames_dir=None, output_dir="visualizations"):
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")

    if summary_csv_path and os.path.exists(summary_csv_path):
        _plot_summary_metrics(summary_csv_path, output_dir)

    if frames_dir:
        _plot_frame_distributions(frames_dir, output_dir)


def _plot_summary_metrics(csv_path, output_dir):
    df = pd.read_csv(csv_path)
    if len(df) == 0: return

    plt.figure(figsize=(10, 8))
    df_sorted = df.sort_values('gain_mean', ascending=True)

    for i, row in df_sorted.iterrows():
        bev = row['bev_mean']
        ref = row['refined_mean']
        color = '#2ca02c' if row['gain_mean'] > 0 else '#d62728'

        plt.plot([0, 1], [bev, ref], color=color, linewidth=2.5, marker='o', markersize=8)
        plt.text(-0.05, bev, f"{row['metric']}\n{bev:.3f}", ha='right', va='center', fontsize=9)
        plt.text(1.05, ref, f"{ref:.3f}", ha='left', va='center', fontsize=9)

    plt.xticks([0, 1], ['BEV (Baseline)', 'Refined'], fontsize=12, fontweight='bold')
    plt.xlim(-0.3, 1.3)
    plt.ylabel('Metric Score', fontsize=12)
    plt.title('Global Impact of Refinement Across Metrics', fontsize=15, pad=20)
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '01_metric_slope_chart.png'), dpi=300, bbox_inches='tight')
    plt.close()


def _plot_frame_distributions(frames_dir, output_dir):
    all_files = glob.glob(os.path.join(frames_dir, '**', '*_metrics_*.csv'), recursive=True)
    if not all_files:
        print("No individual frame CSVs found.")
        return

    data = []
    for f in all_files:
        try:
            df = pd.read_csv(f)
            path_parts = os.path.normpath(f).split(os.sep)

            # Extract category (e.g., 'fight' from 'fight12')
            category = "unknown"
            for i, part in enumerate(path_parts):
                if part.startswith("pair") and i + 1 < len(path_parts):
                    category = "".join([c for c in path_parts[i + 1] if not c.isdigit()])
                    break

            df['category'] = category
            data.append(df)
        except Exception:
            pass

    if not data: return
    full_df = pd.concat(data, ignore_index=True)
    if 'metric' not in full_df.columns: return

    # 2. Histogram of Gains
    main_metrics = ['pcc_pose', 'l2_pose', 'chamfer_distance']
    metrics_present = [m for m in main_metrics if m in full_df['metric'].values]
    if not metrics_present:
        metrics_present = full_df['metric'].unique()[:11]

    fig, axes = plt.subplots(len(metrics_present), 1, figsize=(10, 4 * len(metrics_present)))
    if len(metrics_present) == 1: axes = [axes]

    for ax, metric in zip(axes, metrics_present):
        subset = full_df[full_df['metric'] == metric]
        sns.histplot(data=subset, x='gain', hue='category', bins=30, kde=True, alpha=0.5, element="step", ax=ax)
        ax.axvline(x=0, color='black', linestyle='--', linewidth=2)
        ax.axvline(x=subset['gain'].mean(), color='red', linestyle=':', linewidth=2)
        ax.set_title(f'Improvement Distribution: {metric}', fontsize=13)
        ax.set_xlabel('Gain (Positive = Refinement Helped)', fontsize=11)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '02_gain_histograms.png'), dpi=300)
    plt.close()


if __name__ == '__main__':
    # Update these paths to match your folder structure
    create_enhanced_visualizations(
        summary_csv_path='output/summary_ldata0.0001_lprior0.01.csv',
        frames_dir='output/'
    )