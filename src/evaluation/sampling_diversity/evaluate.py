import csv
import os

from evaluation.sampling_diversity.diversity import EvalConfig as DivConfig, evaluate_goal1_dualhuman_vs_cinn
from evaluation.sampling_diversity.plausibility import EvalConfig as PlausConfig, evaluate_pose_kid_dualhuman_vs_cinn


def main():
    div_cfg = DivConfig()
    div_results = evaluate_goal1_dualhuman_vs_cinn(div_cfg)

    plaus_cfg = PlausConfig()
    plaus_results = evaluate_pose_kid_dualhuman_vs_cinn(plaus_cfg)


    # 3) Build a shared table
    # Compute mean APDs from the diversity rows
    rows = div_results["rows"]
    mean_cinn_apd = sum(r["cinn_apd"] for r in rows) / len(rows) if rows else 0.0
    mean_dual_apd = sum(r["dualhuman_apd"] for r in rows) / len(rows) if rows else 0.0

    out_dir = plaus_cfg.output_dir
    os.makedirs(out_dir, exist_ok=True)

    combined_csv = os.path.join(out_dir, "combined_plausibility_diversity_summary.csv")

    fieldnames = [
        "method",
        "kid_mean",
        "kid_std",
        "mean_apd",
        "n_pairs_kid",
        "n_pairs_apd",
        "R_kid",
        "n_samples_per_pair_apd",
    ]

    rows_out = [
        {
            "method": "cinn",
            "kid_mean": plaus_results["cinn_kid_mean"],
            "kid_std": plaus_results["cinn_kid_std"],
            "mean_apd": mean_cinn_apd,
            "n_pairs_kid": plaus_results["n_pairs"],
            "n_pairs_apd": div_cfg.n_pairs,
            "R_kid": plaus_results["R"],
            "n_samples_per_pair_apd": div_cfg.n_samples_per_pair,
        },
        {
            "method": "dualhuman",
            "kid_mean": plaus_results["dual_kid_mean"],
            "kid_std": plaus_results["dual_kid_std"],
            "mean_apd": mean_dual_apd,
            "n_pairs_kid": plaus_results["n_pairs"],
            "n_pairs_apd": div_cfg.n_pairs,
            "R_kid": plaus_results["R"],
            "n_samples_per_pair_apd": div_cfg.n_samples_per_pair,
        },
    ]

    with open(combined_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"Saved combined summary to: {combined_csv}")


if __name__ == "__main__":
    main()