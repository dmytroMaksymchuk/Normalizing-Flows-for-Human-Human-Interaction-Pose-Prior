import os

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import WandbLogger

from human_body_prior.tools.model_loader import load_model
from human_body_prior.models.vposer_model import VPoser
from human_body_prior.body_model.body_model import BodyModel

from CINN.datamodule import Hi4DDataModule
from CINN.cinn_proxemics_module import CINNProxemicsModule
from callbacks.visualization import VisualizationCallback

VPOSER_DIR  = r"../../vposer/V02_05"
SMPLX_NPZ   = r"../../smplx_repo/models/smplx/SMPLX_NEUTRAL.npz"
HI4D_ROOT   = r"D:/Hi4D_fixed"
OUT_VIS_DIR = r"./output/debug_CINN_proxemics"
CKPT_DIR    = r"./output/trained_models/cinn_proxemics"




EXCLUDE = (
    "pair10/argue10/smplx_npz/*.npz",
    "pair13/*/smplx_npz/*.npz",
    "pair17/*/smplx_npz/*.npz",
    "pair23/highfive23/smplx_npz/*.npz",
    "pair23/leg23/smplx_npz/*.npz",
)
torch.set_float32_matmul_precision("medium")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(OUT_VIS_DIR, exist_ok=True)

    vp, _ = load_model(
        VPOSER_DIR, model_code=VPoser,
        remove_words_in_model_weights="vp_model.",
        disable_grad=True,
    )
    vp = vp.to(device)

    # bm = BodyModel(bm_fname=SMPLX_NPZ, num_betas=16, num_expressions=None).to("cpu")

    dm = Hi4DDataModule(
        hi4d_root=HI4D_ROOT,
        batch_size=256,
        exclude_patterns=EXCLUDE,
        num_workers=0,
        seed=13,
    )
    dm.setup()

    trans_mean, trans_std = dm.compute_translation_stats(device=device)
    print(f"Trans_mean: ", trans_mean, " trans_std: ", trans_std)

    module = CINNProxemicsModule(
        vposer=vp,
        lr=1e-4,
        lambda_sym=1.0,
        latentD=int(vp.latentD),
        hidden_dim=256,
        n_layers=8,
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
        # VisualizationCallback(
        #     dataset=dm.train_ds.dataset,
        #     bm=bm,
        #     out_dir=OUT_VIS_DIR,
        #     every_n_epochs=10,
        # ),
    ]

    wandb_logger = WandbLogger(
        project="cinn-proxemics",
        name="03-03-first-run",  # optional human-readable run name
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

    trainer.fit(module, datamodule=dm)
    trainer.test(module, datamodule=dm, ckpt_path="best")


if __name__ == "__main__":
    main()
