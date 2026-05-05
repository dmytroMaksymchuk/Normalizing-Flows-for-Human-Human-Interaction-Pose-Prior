import os
import glob
import pandas as pd

def find_worst_performing_frames(frames_dir, metric='joint_pa_mpjpe', top_n=5):
    # Find all the individual CSVs
    all_files = glob.glob(os.path.join(frames_dir, '**', '*_metrics_*.csv'), recursive=True)
    if not all_files:
        print("No individual frame CSVs found.")
        return

    data = []
    for f in all_files:
        try:
            df = pd.read_csv(f)

            # Extract identifiers from path
            path_parts = os.path.normpath(f).split(os.sep)

            # Get frame details
            frame_id = "unknown"
            for part in path_parts:
                if "metrics" in part:
                    frame_id = part.split('_metrics')[0]
                    break

            category = "unknown"
            pair = "unknown"
            cam = "unknown"

            for i, part in enumerate(path_parts):
                if part.startswith("pair"):
                    pair = part
                    if i + 1 < len(path_parts):
                        category = "".join([c for c in path_parts[i+1] if not c.isdigit()])
                    if i + 2 < len(path_parts) and ("cam" in path_parts[i + 2].lower() or path_parts[i + 2].isdigit()):
                        cam = path_parts[i+2]
                    break

            # Add metadata to the dataframe
            df['frame_id'] = frame_id
            df['category'] = category
            df['pair'] = pair
            df['cam'] = cam
            df['file_path'] = f

            data.append(df)
        except Exception:
            pass

    if not data:
        print("Failed to load data from CSVs")
        return

    full_df = pd.concat(data, ignore_index=True)

    if metric not in full_df['metric'].values:
        print(f"Metric '{metric}' not found. Available metrics:")
        print(full_df['metric'].unique())
        return

    # Filter to only the requested metric
    metric_df = full_df[full_df['metric'] == metric].copy()

    # For error metrics like MPJPE, "worst" can mean two things:
    # 1. Worst final result (highest refined_val / refined_mean)
    # 2. Worst degradation (lowest/most negative gain)

    # Let's show both!
    print(f"\n{'='*80}")
    print(f"  WORST PERFORMING FRAMES FOR: {metric}")
    print(f"{'='*80}\n")

    # 1. Worst absolute final error
    print(f"--- Top {top_n} Worst Final Errors (Highest Refined Value) ---")

    # Figure out the exact column names (could be refined_mean or refined_val)
    ref_col = 'refined' if 'refined' in metric_df.columns else 'refined_mean'
    bev_col = 'bev' if 'bev' in metric_df.columns else 'bev_mean'
    gain_col = 'gain' if 'gain' in metric_df.columns else 'gain_mean'

    worst_absolute = metric_df.sort_values(ref_col, ascending=False).head(top_n)

    for i, (_, row) in enumerate(worst_absolute.iterrows(), 1):
        print(f"{i}. {row['pair']}/{row['category']}/cam_{row['cam']}/{row['frame_id']}")
        print(f"   Final Error: {row[ref_col]:.4f}  (Started at {row[bev_col]:.4f}, Gain: {row[gain_col]:.4f})")
        print(f"   Path: {row['file_path']}\n")

    # 2. Worst degradation (where the model made it the most worse)
    print(f"--- Top {top_n} Worst Degradations (Most Negative Gain) ---")
    worst_degradations = metric_df.sort_values(gain_col, ascending=True).head(top_n)

    for i, (_, row) in enumerate(worst_degradations.iterrows(), 1):
        print(f"{i}. {row['pair']}/{row['category']}/cam_{row['cam']}/{row['frame_id']}")
        print(f"   Gain: {row[gain_col]:.4f}  (Started at {row[bev_col]:.4f} -> Ended at {row[ref_col]:.4f})")
        print(f"   Path: {row['file_path']}\n")

if __name__ == '__main__':
    #metric = 'joint_pa_mpjpe'
    metric = 'pa_mpjpe_mean'
    find_worst_performing_frames(frames_dir='output/BEV_refine_simultaneous_64_6_unweighted', top_n=10, metric=metric)
