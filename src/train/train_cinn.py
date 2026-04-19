import os
os.environ["WANDB_DEBUG"] = "true"
os.environ["WANDB_CORE_DEBUG"] = "true"
os.environ["WANDB__SERVICE_WAIT"] = "300"


hidden_dim = 128
n_layers = 12
window_size = 30
experiment_name = f"tr_10_go_6_upweighted_{hidden_dim}_{n_layers}_window-{window_size}_cinn_proxemics"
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
from external.human_body_prior.body_model.body_model import BodyModel

from CINN.datamodule import Hi4DDataModule
from CINN.cinn_proxemics_module import CINNProxemicsModule
from callbacks.visualization import VisualizationCallback


VPOSER_DIR  = r"../../external/vposer/V02_05"
# SMPLX_NPZ   = r"../../external/smplx_repo/models/smplx/SMPLX_NEUTRAL.npz"
HI4D_ROOT   = r"E://TUDelft/Thesis/Hi4D"
# HI4D_ROOT   = r"F://Hi4D"
OUT_VIS_DIR = r"./output/debug_CINN_proxemics"
CKPT_DIR    = f"./output/trained_models/cinn_proxemics/{experiment_name}"
os.makedirs(CKPT_DIR, exist_ok=True)

SEED = 13


EXCLUDE = ()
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
