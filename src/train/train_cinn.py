import os
from pathlib import Path
os.environ["WANDB_DEBUG"] = "true"
os.environ["WANDB_CORE_DEBUG"] = "true"
os.environ["WANDB__SERVICE_WAIT"] = "300"


hidden_dim = 64
n_layers = 6
window_size = 30
experiment_name = f"base_prior_cond_{hidden_dim}_{n_layers}_window-{window_size}_cinn_proxemics"
#experiment_name = f"tr_go_upweighted_{hidden_dim}_{n_layers}_window-{window_size}_cinn_proxemics"
#experiment_name = "test2"

import wandb
run = wandb.init(
    project="cinn-proxemics",
    name=experiment_name,
)

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import WandbLogger

from external.human_body_prior.tools.model_loader import load_model
from external.human_body_prior.models.vposer_model import VPoser

from train.CINN.datamodule import Hi4DDataModule
from train.CINN.cinn_proxemics_module import CINNProxemicsModule
from train.callbacks.visualization import VisualizationCallback


PROJECT_ROOT = Path(__file__).resolve().parents[2]

VPOSER_DIR  = str(PROJECT_ROOT / "external" / "vposer" / "V02_05")
SMPLX_NPZ   = str(PROJECT_ROOT / "external" / "smplx_repo" / "models" / "smplx" / "SMPLX_NEUTRAL.npz")
HI4D_ROOT   = r"E://TUDelft/Thesis/Hi4D"
# HI4D_ROOT   = r"F://Hi4D"
OUT_VIS_DIR = str(PROJECT_ROOT / "output" / "debug_CINN_proxemics")
CKPT_DIR    = str(PROJECT_ROOT / "output" / "trained_models" / "cinn_proxemics" / experiment_name)
os.makedirs(CKPT_DIR, exist_ok=True)

SEED = 13


EXCLUDE = ()
ONLINE_AUG_ENABLED = False
ONLINE_AUG_CONFIG = {
    "sigma_z": 0.15,
    "sigma_trans": 0.03,
    "sigma_rot": 0.04,
    "apply_prob": 0.60,
    "contact_opt_prob": 0.50,
    "contact_opt_every_n_steps": 2,
    "contact_opt_steps": 10,
    "contact_opt_lr": 5e-3,
    "contact_threshold": 0.02,
    "contact_margin": 0.005,
    "max_pen_depth_weight": 80.0,
    "max_contact_weight": 20.0,
    "reg_rigid_weight": 0.1,
    "reg_latent_weight": 1.0,
    "early_stop_tol": 1e-4,
    "early_stop_patience": 3,
}
torch.set_float32_matmul_precision("medium")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(OUT_VIS_DIR, exist_ok=True)

    vp, _ = load_model(
        VPOSER_DIR, model_code=VPoser,
        remove_words_in_model_weights="vp_model.",
        disable_grad=True,
    )
    vp = vp.to(device)

    dm = Hi4DDataModule(
        hi4d_root=HI4D_ROOT,
        batch_size=256,
        include_patterns=("smplx_npz/*.npz",),
        exclude_patterns=EXCLUDE,
        num_workers=0,
        seed=SEED,
        window_size=window_size,
    )
    dm.setup()

    trans_mean, trans_std = dm.compute_translation_stats(device=device)
    print(f"Trans_mean: ", trans_mean, " trans_std: ", trans_std)

    module = CINNProxemicsModule(
        vposer=vp,
        lr=1e-4,
        lambda_sym=1.0,
        latentD=int(vp.latentD),
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        online_aug_enabled=ONLINE_AUG_ENABLED,
        smplx_npz_path=SMPLX_NPZ,
        online_aug_config=ONLINE_AUG_CONFIG,
    )
    module.model.set_translation_stats(trans_mean, trans_std)

    callbacks = [
        ModelCheckpoint(
            dirpath=CKPT_DIR,
            filename="best-{epoch:03d}-{val/loss_total:.4f}",
            monitor="val/loss_total",
            mode="min",
            save_top_k=1,
        ),
        EarlyStopping(monitor="val/loss_total", patience=10, mode="min"),
    ]

    wandb_logger = WandbLogger(
        experiment=run,
        save_dir=CKPT_DIR,
        log_model="best",  # uploads checkpoints to wandb
    )

    trainer = pl.Trainer(
        max_epochs=100,
        accelerator="gpu" if device == "cuda" else "cpu",
        devices=1,
        callbacks=callbacks,
        log_every_n_steps=10,
        default_root_dir=CKPT_DIR,
        logger=wandb_logger,
    )

    print("trans_mean:", trans_mean, "trans_std:", trans_std)

    trainer.fit(module, datamodule=dm)
    trainer.test(module, datamodule=dm, ckpt_path="best")


if __name__ == "__main__":
    main()
