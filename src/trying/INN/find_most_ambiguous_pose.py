import numpy as np
import torch
from sklearn.cluster import KMeans

from external.human_body_prior.body_model.body_model import BodyModel
from external.human_body_prior.models.vposer_model import VPoser
from external.human_body_prior.tools.model_loader import load_model
from models.CINN.cinn_prior import ReactionPrior
from trying.INN.reaction_prior_recreation import build_test_dataloaders

def get_frame_key(sample, fallback_idx: int):
    # Try common attributes; adapt these to your SMPLX_Interaction / dataset class.
    for k in ["frame_id", "npz_path", "path", "file_path", "fname"]:
        if hasattr(sample, k):
            v = getattr(sample, k)
            if v is not None:
                return str(v)
    return f"idx_{fallback_idx:06d}"

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vposer_dir = r"../../vposer/V02_05"
    smplx_npz = r"../../smplx_repo/models/smplx/SMPLX_NEUTRAL.npz"
    hi4d_root = r"D:/Hi4D_fixed"
    model_path = r"../train/output/trained_models/cinn_best.pt"

    vp, ps = load_model(
        vposer_dir,
        model_code=VPoser,
        remove_words_in_model_weights="vp_model.",
        disable_grad=True,
    )
    vp = vp.to(device)

    latentD = int(vp.latentD)

    cinn_reaction_model = ReactionPrior(
        vposer=vp,
        latentD=latentD,
        n_layers=8,
        hidden_dim=256,
    ).to(device)
    cinn_ckpt_path = model_path
    state = torch.load(cinn_ckpt_path, map_location=device)
    cinn_reaction_model.load_state_dict(state)
    cinn_reaction_model.eval()

    bm = BodyModel(
        bm_fname=smplx_npz,
        num_betas=16,
        num_expressions=None,
    ).to("cpu")

    full_ds, test_ds, test_dl = build_test_dataloaders(
        hi4d_root=hi4d_root,
        batch_size=1,
        test_ratio=0.1,
        val_ratio=0.1,
    )

    z_As, z_Bs = [], []
    frame_keys = []  # strings in the SAME order as z_As/z_Bs
    # optionally: keep indices so you can later full_ds[i] again
    ds_indices = []

    vp.eval()
    with torch.no_grad():
        for i, batch in enumerate(full_ds):
            if i % 100 == 0:
                print(f"Processing frame {i}/{len(full_ds)}")

            frame_keys.append(get_frame_key(batch, i))
            ds_indices.append(i)

            z_A = vp.encode(batch.poseA.unsqueeze(0).to(device)).mean  # [1, D]
            z_B = vp.encode(batch.poseB.unsqueeze(0).to(device)).mean  # [1, D]
            z_As.append(z_A)
            z_Bs.append(z_B)

    z_As = torch.cat(z_As, dim=0).cpu().numpy()  # [N, D]
    z_Bs = torch.cat(z_Bs, dim=0).cpu().numpy()  # [N, D]

    n_clusters = 100
    min_cluster_size = 5
    top_k = 10
    n_diverse_B = 5

    kmeans = KMeans(n_clusters=n_clusters, random_state=42).fit(z_As)
    labels = kmeans.labels_  # [N]

    cluster_stats = []
    for lbl in range(n_clusters):
        idx = np.where(labels == lbl)[0]
        if idx.size < min_cluster_size:
            continue

        zB = z_Bs[idx]
        var_score = zB.var(axis=0).mean()

        # Representative A frame: nearest z_A to the cluster center (medoid-ish).
        centerA = kmeans.cluster_centers_[lbl]
        dA = ((z_As[idx] - centerA) ** 2).sum(axis=1)
        rep_i = idx[np.argmin(dA)]

        # "Most diverse B" frames inside the cluster: farthest from mean z_B.
        meanB = zB.mean(axis=0)
        dB = ((zB - meanB) ** 2).sum(axis=1)
        diverse_local = np.argsort(dB)[-n_diverse_B:][::-1]
        diverse_idx = idx[diverse_local]

        cluster_stats.append({
            "lbl": lbl,
            "var_score": float(var_score),
            "size": int(idx.size),
            "rep_i": int(rep_i),
            "diverse_idx": [int(j) for j in diverse_idx],
        })

    cluster_stats.sort(key=lambda d: d["var_score"], reverse=True)

    print("\nTop ambiguous pose-A clusters (by Var[z_B | cluster(z_A)]):")
    for rank, c in enumerate(cluster_stats[:top_k], 1):
        print(f"\n#{rank}  cluster={c['lbl']}  size={c['size']}  var_score={c['var_score']:.4f}")
        print(f"  Representative frame: {frame_keys[c['rep_i']]}  (dataset index {c['rep_i']})")
        print("  Diverse-B frames in same A-cluster:")
        for j in c["diverse_idx"]:
            print(f"    - {frame_keys[j]}  (dataset index {j})")
if __name__ == "__main__":
    main()