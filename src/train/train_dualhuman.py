import os
os.environ["WANDB_DEBUG"] = "true"
os.environ["WANDB_CORE_DEBUG"] = "true"
os.environ["WANDB__SERVICE_WAIT"] = "300"

hidden_dim  = 64
n_layers    = 6
window_size = 30
experiment_name = (
    f"act-norm_perm_merge_ELU_{hidden_dim}_{n_layers}"
    f"_window-{window_size}_dualhuman"
)

import wandb
run = wandb.init(
    project="dualhuman-prior",
    name=experiment_name,
)

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import WandbLogger

from external.human_body_prior.tools.model_loader import load_model
from external.human_body_prior.models.vposer_model import VPoser

from CINN.datamodule import Hi4DDataModule
from DualHuman.dualhuman_module import DualHumanModule


VPOSER_DIR  = r"../../external/vposer/V02_05"
HI4D_ROOT   = r"D:\Hi4D"
CKPT_DIR    = f"./output/trained_models/dualhuman/{experiment_name}"
os.makedirs(CKPT_DIR, exist_ok=True)

SEED    = 13
EXCLUDE = ()
torch.set_float32_matmul_precision("medium")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # ------------------------------------------------------------------ #
    # VPoser
    # ------------------------------------------------------------------ #
    vp, _ = load_model(
        VPOSER_DIR, model_code=VPoser,
        remove_words_in_model_weights="vp_model.",
        disable_grad=True,
    )
    vp = vp.to(device)

    # ------------------------------------------------------------------ #
    # Data
    # ------------------------------------------------------------------ #
    dm = Hi4DDataModule(
        hi4d_root=HI4D_ROOT,
        batch_size=256,
        exclude_patterns=EXCLUDE,
        num_workers=0,
        seed=SEED,
        window_size=window_size,
    )
    dm.setup()

    # ------------------------------------------------------------------ #
    # Module  (no translation stats needed — DualHuman doesn't model pose)
    # ------------------------------------------------------------------ #
    module = DualHumanModule(
        vposer=vp,
        lr=1e-4,
        lambda_sym=1.0,
        latentD=int(vp.latentD),
        hidden_dim=hidden_dim,
        n_layers=n_layers,
    )

    # ------------------------------------------------------------------ #
    # Trainer
    # ------------------------------------------------------------------ #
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
        log_model="best",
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

    trainer.fit(module, datamodule=dm)
    trainer.test(module, datamodule=dm, ckpt_path="best")


if __name__ == "__main__":
    main()
