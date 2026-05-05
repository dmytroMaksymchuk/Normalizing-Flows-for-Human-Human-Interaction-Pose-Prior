import os


class ResultsAccumulator:
    def __init__(self):
        self._data: dict[float, dict[str, dict[str, list[float]]]] = {}

    @staticmethod
    def _higher_is_better(metric_name: str) -> bool:
        return metric_name.startswith("pcc_")

    @classmethod
    def _gain(cls, metric_name: str, bev_mean: float, ref_mean: float) -> float:
        # Positive gain always means refinement improved.
        if cls._higher_is_better(metric_name):
            return ref_mean - bev_mean
        return bev_mean - ref_mean

    def add(self, l_prior, bev_metrics, refined_metrics):
        if l_prior not in self._data:
            self._data[l_prior] = {}
        bucket = self._data[l_prior]
        for k in bev_metrics:
            if k not in bucket:
                bucket[k] = {"bev": [], "refined": []}
            bucket[k]["bev"].append(bev_metrics[k])
            bucket[k]["refined"].append(refined_metrics[k])

    @staticmethod
    def _reduce(values, is_pcc):
        valid = [x for x in values if x != 0.0] if is_pcc else values
        if not valid:
            return 0.0, 0
        return sum(valid) / len(valid), len(valid)

    def print_summary(self):
        for l_prior, metrics in sorted(self._data.items()):
            n_total = len(next(iter(metrics.values()))["bev"])
            print(f"\n{'='*76}")
            print(f"CUMULATIVE SUMMARY  lambda_prior={l_prior}  ({n_total} frames)")
            print(f"{'='*76}")
            print(f"{'Metric':<22} {'BEV mean':>12} {'Ref mean':>12} "
                  f"{'Gain mean':>12} {'n':>6} {'Status':>8}")
            print("-" * 76)
            for k, v in metrics.items():
                is_pcc = k.startswith("pcc_")
                bev_mean, n_bev = self._reduce(v["bev"], is_pcc)
                ref_mean, n_ref = self._reduce(v["refined"], is_pcc)
                n_used = min(n_bev, n_ref)
                if n_used == 0:
                    print(f"{k:<22}  (no valid data)")
                    continue
                gain = self._gain(k, bev_mean, ref_mean)
                status = "better" if gain > 0 else "worse" if gain < 0 else "same"
                print(f"{k:<22} {bev_mean:>12.4f} {ref_mean:>12.4f} "
                      f"{gain:>+12.4f} {n_used:>6} {status:>8}")

    def save_summary(self, out_dir, lambda_data):
        os.makedirs(out_dir, exist_ok=True)
        for l_prior, metrics in sorted(self._data.items()):
            path = os.path.join(out_dir, f"summary_ldata{lambda_data}_lprior{l_prior}.csv")
            rows = ["metric,bev_mean,refined_mean,gain_mean,n_frames"]
            for k, v in metrics.items():
                is_pcc = k.startswith("pcc_")
                bev_mean, n_bev = self._reduce(v["bev"], is_pcc)
                ref_mean, n_ref = self._reduce(v["refined"], is_pcc)
                n_used = min(n_bev, n_ref)
                if n_used == 0:
                    continue
                gain = self._gain(k, bev_mean, ref_mean)
                rows.append(f"{k},{bev_mean:.6f},{ref_mean:.6f},{gain:.6f},{n_used}")
            with open(path, "w") as f:
                f.write("\n".join(rows) + "\n")
            print(f"Saved summary CSV → {path}")