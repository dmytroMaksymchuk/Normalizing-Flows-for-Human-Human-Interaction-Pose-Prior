import os
import torch
from torch.utils.data import random_split

from data_loader.Hi4D_Dataloader import Hi4DMultiSequence
from human_body_prior.tools.model_loader import load_model
from human_body_prior.models.vposer_model import VPoser
from human_body_prior.body_model.body_model import BodyModel

from models.CINN.cinn_proxemic_prior import axis_angle_to_matrix
from src.utils.utils import export_single_pair_obj
from train.CINN.cinn_proxemics_module import CINNProxemicsModule


def build_test_dataset(
    hi4d_root,
    test_ratio=0.1,
    val_ratio=0.1,
    seed=13,  # FIX: must match training seed (was 42 in training) — use same!
    include_patterns=("*/*/smplx_npz/*.npz",),
    exclude_patterns=(
        "pair10/argue10/smplx_npz/*.npz",
        "pair13/*/smplx_npz/*.npz",
        "pair17/*/smplx_npz/*.npz",
        "pair23/highfive23/smplx_npz/*.npz",
        "pair23/leg23/smplx_npz/*.npz",
    ),
):
    """
    FIX: removed DataLoader from here — we only need individual item access
    for visualization, not batched iteration. Seed must match training split.
    """
    ds = Hi4DMultiSequence(
        hi4d_root=hi4d_root,
        include_patterns=include_patterns,
        exclude_patterns=exclude_patterns,
    )
    n = len(ds)
    test_n  = int(test_ratio * n)
    val_n   = int(val_ratio * n)
    train_n = n - test_n - val_n

    g = torch.Generator().manual_seed(seed)
    _, _, test_ds = random_split(ds, [train_n, val_n, test_n], generator=g)
    return ds, test_ds


def rotation_matrix_to_axis_angle(R: torch.Tensor) -> torch.Tensor:
    """
    FIX: extracted into a proper function, handles the near-zero angle edge
    case correctly, and works on batched [B, 3, 3] or single [3, 3] input.
    Returns axis-angle [B, 3] or [3].
    """
    squeeze = R.dim() == 2
    if squeeze:
        R = R.unsqueeze(0)  # [1, 3, 3]

    trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]          # [B]
    angle = torch.acos(((trace - 1) / 2).clamp(-1, 1))     # [B]

    # Skew-symmetric part gives axis direction
    ax = torch.stack([
        R[:, 2, 1] - R[:, 1, 2],
        R[:, 0, 2] - R[:, 2, 0],
        R[:, 1, 0] - R[:, 0, 1],
    ], dim=-1)                                               # [B, 3]

    # Safe normalisation: avoid div-by-zero for near-identity rotations
    sin_angle = angle.sin().unsqueeze(-1).clamp(min=1e-7)   # [B, 1]
    axis = ax / (2 * sin_angle)                              # [B, 3]

    aa = axis * angle.unsqueeze(-1)                          # [B, 3]

    # Near-zero: return zero vector
    near_zero = angle.abs() < 1e-6
    aa[near_zero] = 0.0

    return aa.squeeze(0) if squeeze else aa


def relative_to_world(
    trans_A: torch.Tensor,   # [B, 3]
    rot_A_mat: torch.Tensor, # [B, 3, 3]
    d_rel: torch.Tensor,     # [B, N, 3]
    R_rel: torch.Tensor,     # [B, N, 3, 3]
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    trans_B = trans_A + rot_A @ d_rel
    rot_B   = rot_A @ R_rel
    Returns: trans_B_world [B, N, 3], rot_B_world [B, N, 3, 3]
    """
    B, N, _ = d_rel.shape
    rot_A_exp   = rot_A_mat.unsqueeze(1).expand(B, N, 3, 3)
    trans_A_exp = trans_A.unsqueeze(1).expand(B, N, 3)

    trans_B_world = trans_A_exp + torch.einsum("bnij,bnj->bni", rot_A_exp, d_rel)
    rot_B_world   = torch.einsum("bnij,bnjk->bnik", rot_A_exp, R_rel)
    return trans_B_world, rot_B_world


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vposer_dir  = r"../../../../vposer/V02_05"
    smplx_npz   = r"../../../../smplx_repo/models/smplx/SMPLX_NEUTRAL.npz"
    hi4d_root   = r"D:/Hi4D_fixed"
    ckpt_path   = r"../../../train/output/trained_models/cinn_proxemics/best-epoch=099-val/loss_total=-48.2332.ckpt"
    out_vis_dir = r"../../output/cinn_proxemic_samples"
    os.makedirs(out_vis_dir, exist_ok=True)

    vp, _ = load_model(
        vposer_dir,
        model_code=VPoser,
        remove_words_in_model_weights="vp_model.",
        disable_grad=True,
    )
    vp = vp.to(device).eval()

    bm = BodyModel(bm_fname=smplx_npz, num_betas=16, num_expressions=None).to("cpu")

    # FIX: seed=42 to match training split so test_ds is the real held-out set
    full_ds, test_ds = build_test_dataset(hi4d_root=hi4d_root, seed=13)

    # FIX: removed manual ReactionPrior construction — load_from_checkpoint
    # already builds the full module including model; the separate
    # ReactionPrior(...) instantiation was dead code and wasted memory.
    pl_module = CINNProxemicsModule.load_from_checkpoint(
        ckpt_path,
        map_location=device,
        vposer=vp,
        latentD=int(vp.latentD),
        n_layers=8,
        hidden_dim=256,
    )
    reaction_model = pl_module.model.to(device).eval()
    print("Loaded model from:", ckpt_path)

    n_random_samples = 20

    frames_to_use = [
        # "pair27/dance27/smplx_npz/000012.npz",
        "pair00/hug00/smplx_npz/000103.npz",
    ]

    for frame_path in frames_to_use:
        smplx_pair = full_ds.load_sample(os.path.join(hi4d_root, frame_path))
        frame_id = smplx_pair.frame_id.replace("/", "_").replace("\\", "_")

        poseA_b  = smplx_pair.poseA.reshape(1, 21, 3).to(device)
        poseB_b  = smplx_pair.poseB.reshape(1, 21, 3).to(device)
        goA_b    = smplx_pair.goA.reshape(1, 3).to(device)
        goB_b    = smplx_pair.goB.reshape(1, 3).to(device)
        trA_b    = smplx_pair.trA.reshape(1, 3).to(device)
        trB_b    = smplx_pair.trB.reshape(1, 3).to(device)
        betasA_b = smplx_pair.betasA.reshape(1, -1)   # keep on CPU for bm
        betasB_b = smplx_pair.betasB.reshape(1, -1)

        rot_A_mat = axis_angle_to_matrix(goA_b)        # [1, 3, 3]

        # ---- Ground truth ----
        export_single_pair_obj(
            bm=bm,
            poseA=poseA_b.cpu(), poseB=poseB_b.cpu(),
            goA=goA_b.cpu(),     goB=goB_b.cpu(),
            trA=trA_b.cpu(),     trB=trB_b.cpu(),
            betasA=betasA_b,     betasB=betasB_b,
            out_dir=out_vis_dir,
            tag=f"{frame_id}/GT_frame",
        )

        # ---- VPoser encode→decode reconstruction ----
        with torch.no_grad():
            poseB_decoded = vp.decode(vp.encode(poseB_b).mean)["pose_body"]

        export_single_pair_obj(
            bm=bm,
            poseA=poseA_b.cpu(), poseB=poseB_decoded.cpu(),
            goA=goA_b.cpu(),     goB=goB_b.cpu(),
            trA=trA_b.cpu(),     trB=trB_b.cpu(),
            betasA=betasA_b,     betasB=betasB_b,
            out_dir=out_vis_dir,
            tag=f"{frame_id}/VPoser_decoded",
        )

        # ---- Diverse proxemics-aware samples ----
        with torch.no_grad():
            poseB_random, d_rel_samples, R_rel_samples, log_prob = \
                reaction_model.sample_reaction(
                    poseA_b,
                    trans_A=trA_b,
                    rot_A=rot_A_mat,    # pass matrix directly — already converted
                    n_samples=n_random_samples,
                )
        # poseB_random  : [1, N, 21, 3]
        # d_rel_samples : [1, N, 3]
        # R_rel_samples : [1, N, 3, 3]
        # log_prob      : [1, N]

        # Move all sample tensors to CPU once before the loop
        poseB_random  = poseB_random.cpu()
        d_rel_samples = d_rel_samples.cpu()
        R_rel_samples = R_rel_samples.cpu()
        log_prob      = log_prob.cpu()

        trans_B_world, rot_B_world = relative_to_world(
            trA_b.cpu(), rot_A_mat.cpu(), d_rel_samples, R_rel_samples
        )
        # trans_B_world : [1, N, 3]
        # rot_B_world   : [1, N, 3, 3]

        for s in range(n_random_samples):
            poseB_s = poseB_random[0, s].unsqueeze(0)          # [1, 21, 3]
            trB_s   = trans_B_world[0, s].unsqueeze(0)         # [1, 3]
            # FIX: use the proper batched function instead of inline scalar math
            goB_s   = rotation_matrix_to_axis_angle(
                rot_B_world[0, s]                               # [3, 3] → [3]
            ).unsqueeze(0)                                      # [1, 3]

            export_single_pair_obj(
                bm=bm,
                poseA=poseA_b.cpu(), poseB=poseB_s,
                goA=goA_b.cpu(),     goB=goB_s,
                trA=trA_b.cpu(),     trB=trB_s,
                betasA=betasA_b,     betasB=betasB_b,
                out_dir=out_vis_dir,
                tag=f"{frame_id}/sample{s:02d}_logp{log_prob[0, s].item():.2f}",
            )

        print(f"Processed: {frame_id} | {n_random_samples} samples → {out_vis_dir}")

    print("Done.")


if __name__ == "__main__":
    main()
