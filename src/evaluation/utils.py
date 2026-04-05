import math

import torch
from torch.utils.data import random_split
import random

from data_loader.Hi4D_Dataloader import Hi4DMultiSequence
from human_body_prior.models.vposer_model import VPoser
from human_body_prior.tools.model_loader import load_model
from train.CINN.cinn_proxemics_module import CINNProxemicsModule
from models.INN_dualhuman.dualhuman_prior import ReactionPrior as DualHumanReactionPrior


# Loading models -----------------------------------------------
def load_vposer(vposer_dir: str, device: str):
    vp, _ = load_model(
        vposer_dir,
        model_code=VPoser,
        remove_words_in_model_weights="vp_model.",
        disable_grad=True,
    )
    return vp.to(device).eval()


def load_my_model(my_ckpt_path: str, vposer, device: str):
    pl_module = CINNProxemicsModule.load_from_checkpoint(
        my_ckpt_path,
        map_location=device,
        vposer=vposer,
        latentD=int(vposer.latentD),
        n_layers=8,
        hidden_dim=256,
    )
    return pl_module.model.to(device).eval()

def load_dualhuman_model(dualhuman_ckpt_path: str, vposer, device: str):
    latentD = int(vposer.latentD)
    model = DualHumanReactionPrior(
        vposer=vposer,
        latentD=latentD,
        hidden_dim=256,
        n_layers=8,
    ).to(device)

    state = torch.load(dualhuman_ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model

# --------------------------------------------------------------

# Dataset loading -----------------------------------------------
def build_test_dataset(
    hi4d_root,
    test_ratio=0.1,
    val_ratio=0.1,
    seed=13,
    include_patterns=("*/*/smplx_npz/*.npz",),
    exclude_patterns=(),
):
    ds = Hi4DMultiSequence(
        hi4d_root=hi4d_root,
        include_patterns=include_patterns,
        exclude_patterns=exclude_patterns,
    )

    n = len(ds)
    test_n = int(test_ratio * n)
    val_n = int(val_ratio * n)
    train_n = n - test_n - val_n

    g = torch.Generator().manual_seed(seed)
    _, _, test_ds = random_split(ds, [train_n, val_n, test_n], generator=g)
    return ds, test_ds
# --------------------------------------------------------------

# Data handling -----------------------------------------------
def unpack_sample(sample):
    if hasattr(sample, "poseA"):
        frame_id = getattr(sample, "frame_id", "unknown_frame")
        return {
            "poseA": sample.poseA,
            "poseB": sample.poseB,
            "goA": sample.goA,
            "goB": sample.goB,
            "trA": sample.trA,
            "trB": sample.trB,
            "frame_id": frame_id,
        }

    poseA, poseB, goA, goB, trA, trB, betasA, betasB, frame_id = sample
    return {
        "poseA": poseA,
        "poseB": poseB,
        "goA": goA,
        "goB": goB,
        "trA": trA,
        "trB": trB,
        "frame_id": frame_id,
    }


def to_batch_tensors(sample_dict, device: str):
    return {
        "poseA": sample_dict["poseA"].reshape(1, 21, 3).to(device),
        "poseB": sample_dict["poseB"].reshape(1, 21, 3).to(device),
        "goA": sample_dict["goA"].reshape(1, 3).to(device),
        "goB": sample_dict["goB"].reshape(1, 3).to(device),
        "trA": sample_dict["trA"].reshape(1, 3).to(device),
        "trB": sample_dict["trB"].reshape(1, 3).to(device),
        "betasA": sample_dict.get("betasA", torch.zeros(1, 16)).to(device),
        "betasB": sample_dict.get("betasB", torch.zeros(1, 16)).to(device),
        "frame_id": sample_dict["frame_id"],
    }

# --------------------------------------------------------------

# Corrupt -----------------------------------------------
def randn_like_seeded(x: torch.Tensor, seed: int):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(x.shape, generator=g, device="cpu", dtype=x.dtype).to(x.device)

def sample_random_test_indices(test_ds, n_pairs: int, seed: int):
    rng = random.Random(seed)
    all_indices = list(range(len(test_ds)))
    return rng.sample(all_indices, min(n_pairs, len(all_indices)))
def make_noisy_variant(
    poseB: torch.Tensor,
    trB: torch.Tensor,
    goB: torch.Tensor,
    pose_sigma: float,
    trans_sigma: float,
    rot_sigma: float,
    seed: int,
):
    pose_noise = randn_like_seeded(poseB, seed + 0)
    trans_noise = randn_like_seeded(trB, seed + 1)
    rot_noise = randn_like_seeded(goB, seed + 2)

    poseB_noisy = poseB + pose_sigma * pose_noise
    trB_noisy = trB + trans_sigma * trans_noise
    goB_noisy = goB + rot_sigma * rot_noise

    return poseB_noisy, trB_noisy, goB_noisy
# --------------------------------------------------------------

# Probability Evaluation -----------------------------------------------
def diag_gaussian_log_prob(x: torch.Tensor, mu: torch.Tensor, log_sigma: torch.Tensor):
    var = torch.exp(2.0 * log_sigma).clamp_min(1e-8)
    return -0.5 * (((x - mu) ** 2) / var + 2.0 * log_sigma + math.log(2.0 * math.pi)).sum(dim=-1)
# --------------------------------------------------------------