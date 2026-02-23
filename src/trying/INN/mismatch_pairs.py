import os

import torch
from torch import optim

from data_loader.Hi4D_Dataloader import Hi4DMultiSequence
from human_body_prior.tools.model_loader import load_model
from human_body_prior.models.vposer_model import VPoser
from human_body_prior.body_model.body_model import BodyModel

from models.INN_dualhuman.dualhuman_prior import ReactionPrior
from models.INN_dualhuman.cinn_prior import ReactionPrior as ReactionPriorCINN
from src.utils.utils import export_single_pair_obj
from src.trying.INN.sample_test_cINN import build_test_dataloaders


def sanity_check_6pairs_export(
    ds,
    reaction_prior_cinn,
    vposer,
    bm,
    out_dir,
    k=6,
    seed=123,
    indices=None,
):

    os.makedirs(out_dir, exist_ok=True)
    device = next(reaction_prior_cinn.parameters()).device

    g = torch.Generator(device="cpu").manual_seed(seed)
    if indices is None:
        idxs = torch.randperm(len(ds), generator=g)[:k].tolist()
    else:
        assert len(indices) == k
        idxs = list(indices)

    poseA_list, poseB_list = [], []
    meta_list = []  # store whatever you need for exporting
    for idx in idxs:
        item = ds[idx]
        # dataset tuple: poseA, poseB, goA, goB, trA, trB, betasA, betasB, frame_id
        poseA, poseB, goA, goB, trA, trB, betasA, betasB, frame_id = item

        poseA = poseA.unsqueeze(0).to(device)  # [1,21,3]
        poseB = poseB.unsqueeze(0).to(device)

        poseA_list.append(poseA)
        poseB_list.append(poseB)

        meta_list.append({
            "idx": idx,
            "frame_id": frame_id,
            "goA": goA.unsqueeze(0).to("cpu"),
            "goB": goB.unsqueeze(0).to("cpu"),
            "trA": trA.unsqueeze(0).to("cpu"),
            "trB": trB.unsqueeze(0).to("cpu"),
            "betasA": betasA.unsqueeze(0).to("cpu"),
            "betasB": betasB.unsqueeze(0).to("cpu"),
        })

    poseA = torch.cat(poseA_list, dim=0)  # [k,21,3]
    poseB = torch.cat(poseB_list, dim=0)  # [k,21,3]

    # ---- Make a mismatch permutation (no fixed points) ----
    perm = torch.randperm(k, generator=g)
    if torch.any(perm == torch.arange(k)):
        perm = torch.roll(perm, shifts=1)
    poseB_mis = poseB[perm]

    # ---- Compute logp for matched and mismatched ----
    reaction_prior_cinn.eval()
    vposer.eval()

    with torch.no_grad():
        zA = reaction_prior_cinn.encode_pose(poseA)      # [k,D]
        zB = reaction_prior_cinn.encode_pose(poseB)      # [k,D]
        zB_mis = reaction_prior_cinn.encode_pose(poseB_mis)

        logp_match = reaction_prior_cinn.flow.log_prob(zB, c=zA)       # [k]
        logp_mis   = reaction_prior_cinn.flow.log_prob(zB_mis, c=zA)   # [k]

    # ---- Export OBJs and print per-pair scores ----
    from src.utils.utils import export_single_pair_obj  # you already use this

    for i in range(k):
        meta = meta_list[i]
        idx = meta["idx"]
        frame_id = meta["frame_id"]

        # matched export
        tag_match = f"i{i}_idx{idx}_frame{frame_id}_MATCH_logp{logp_match[i].item():.3f}"
        export_single_pair_obj(
            bm=bm,
            poseA=poseA[i:i + 1].detach().cpu(),
            poseB=poseB[i:i + 1].detach().cpu(),
            goA=meta["goA"], goB=meta["goB"],
            trA=meta["trA"], trB=meta["trB"],
            betasA=meta["betasA"], betasB=meta["betasB"],
            out_dir=out_dir,
            tag=tag_match,
        )

        # mismatched export (note: B comes from perm[i])
        j = perm[i].item()
        metaB = meta_list[j]

        tag_mis = f"i{i}_idx{idx}_frame{frame_id}_MISMATCH_logp{logp_mis[i].item():.3f}_from_j{j}_idx{metaB['idx']}"
        export_single_pair_obj(
            bm=bm,
            poseA=poseA[i:i + 1].detach().cpu(),
            poseB=poseB_mis[i:i + 1].detach().cpu(),
            goA=meta["goA"], goB=meta["goB"],   # use B's global orient if you want B to look correct
            trA=meta["trA"], trB=meta["trB"],   # and B's translation
            betasA=meta["betasA"], betasB=meta["betasB"],
            out_dir=out_dir,
            tag=tag_mis,
        )

        print(f"[{i}] idx={idx} frame={frame_id}  "
              f"logp_match={logp_match[i].item():.4f}  "
              f"logp_mismatch={logp_mis[i].item():.4f}  "
              f"(B from j={j}, idx_j={metaB['idx']})")

    # Simple summary
    acc = (logp_match > logp_mis).float().mean().item()
    margin = (logp_match - logp_mis).mean().item()
    print(f"\nSummary over {k} pairs: P(match > mismatch)={acc:.3f}, mean margin={margin:.3f} nats")

    return {
        "indices": idxs,
        "perm": perm.tolist(),
        "logp_match": logp_match.detach().cpu(),
        "logp_mismatch": logp_mis.detach().cpu(),
    }

if __name__ == '__main__':
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vposer_dir = r"../../../vposer/V02_05"
    smplx_npz = r"../../../smplx_repo/models/smplx/SMPLX_NEUTRAL.npz"
    hi4d_root = r"D:/Hi4D_fixed"
    ckpt_path = r"../../train/output/trained_models/dual_human_best.pt"
    out_vis_dir = r"../output/inn_optimize_denoise_obj"

    vp, ps = load_model(
        vposer_dir,
        model_code=VPoser,
        remove_words_in_model_weights="vp_model.",
        disable_grad=True,
    )
    vp = vp.to(device)

    latentD = int(vp.latentD)

    dualhuman_reaction_model = ReactionPrior(
        vposer=vp,
        latentD=latentD,
        hidden_dim=256,
        n_layers=8,
    ).to(device)

    state = torch.load(ckpt_path, map_location=device)
    dualhuman_reaction_model.load_state_dict(state)
    dualhuman_reaction_model.eval()

    cinn_reaction_model = ReactionPriorCINN(
        vposer=vp,
        latentD=latentD,
        n_layers=8,
        hidden_dim=256,
    ).to(device)
    cinn_ckpt_path = r"../../train/output/trained_models/cinn_best.pt"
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

    # Run the sanity check and export
    results = sanity_check_6pairs_export(
        ds=test_ds,
        reaction_prior_cinn=cinn_reaction_model,
        vposer=vp,
        bm=bm,
        out_dir=out_vis_dir,
        k=6,
        seed=123,
    )


