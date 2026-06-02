import argparse
from dataclasses import dataclass
import os
from pathlib import Path
os.environ["WANDB_DEBUG"] = "true"
os.environ["WANDB_CORE_DEBUG"] = "true"
os.environ["WANDB__SERVICE_WAIT"] = "300"

# Keep data protocol explicit for fair comparisons.
# Temporarily disabled to test if augmentation is causing the loss spike
# INCLUDE_AUGMENTED_AFTER_SPLIT = False

import wandb

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import WandbLogger

from external.human_body_prior.tools.model_loader import load_model
from external.human_body_prior.models.vposer_model import VPoser

from train.CINN.hi4d_datamodule import Hi4DDataModule
from train.CINN.interx_datamodule import InterXDataModule
from train.DualHuman.dualhuman_module import DualHumanModule


PROJECT_ROOT = Path(__file__).resolve().parents[2]

VPOSER_DIR  = str(PROJECT_ROOT / "external" / "vposer" / "V02_05")
HI4D_ROOT   = r"E://TUDelft/Thesis/Hi4D"
INTERX_ROOT  = str(PROJECT_ROOT / "external" / "Inter-X-dataset")

SEED    = 13
EXCLUDE = ()
torch.set_float32_matmul_precision("medium")


hidden_dim  = 128
n_layers    = 8
window_size = 30
fps_downsample = 4

lr = 2e-4
lambda_sym = 1.0
lambda_prox = 0.1
temperature = 1.0
prox_warmup_epochs = 30
prox_detach_pred = True
grad_clip = 1.0

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("proxemics", "pose_only"), default="proxemics")
    parser.add_argument("--train-dataset", choices=("hi4d", "interx"), default="interx")
    parser.add_argument("--train-root", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--fps-downsample", type=int, default=fps_downsample)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--subset-ratio", type=float, default=1.0)
    parser.add_argument("--prox-warmup-epochs", type=int, default=prox_warmup_epochs)
    parser.add_argument(
        "--no-prox-detach-pred",
        action="store_false",
        dest="prox_detach_pred",
        default=prox_detach_pred,
    )
    parser.add_argument("--grad-clip", type=float, default=grad_clip)
    return parser


@torch.no_grad()
def preinit_actnorm(module: DualHumanModule, dataloader, device: str, max_batches: int = 2):
    module.eval()
    seen = 0
    for batch in dataloader:
        if batch.poseA.shape[0] < 2:
            continue

        poseA = batch.poseA.to(device)
        poseB = batch.poseB.to(device)
        trA = batch.trA.to(device)
        trB = batch.trB.to(device)
        goA = batch.goA.to(device)
        goB = batch.goB.to(device)

        if goA.dim() == 3 and goA.shape[1] == 1:
            goA = goA.squeeze(1)
        if goB.dim() == 3 and goB.shape[1] == 1:
            goB = goB.squeeze(1)

        module.model(poseA, poseB, trA, goA, trB, goB)
        seen += 1
        if seen >= max_batches:
            break
    module.train()


@torch.no_grad()
def compute_u_stats(module: DualHumanModule, dataloader, device: str, max_batches: int = 50):
    module.eval()
    count = 0
    mean = None
    m2 = None

    for idx, batch in enumerate(dataloader):
        poseA = batch.poseA.to(device)
        poseB = batch.poseB.to(device)

        uA, _, _ = module.model.encode_pose_to_u(poseA)
        uB, _, _ = module.model.encode_pose_to_u(poseB)
        u = torch.cat([uA, uB], dim=0)

        batch_count = u.shape[0]
        batch_mean = u.mean(dim=0)
        batch_m2 = ((u - batch_mean) ** 2).sum(dim=0)

        if count == 0:
            mean = batch_mean
            m2 = batch_m2
            count = batch_count
        else:
            total = count + batch_count
            delta = batch_mean - mean
            mean = mean + delta * (batch_count / total)
            m2 = m2 + batch_m2 + delta.pow(2) * (count * batch_count / total)
            count = total

        if max_batches is not None and idx + 1 >= max_batches:
            break

    if count == 0:
        raise RuntimeError("No batches available to compute u stats.")

    var = m2 / max(count - 1, 1)
    std = torch.sqrt(var)
    return mean, std


def main():
    args = build_parser().parse_args()

    pl.seed_everything(args.seed, workers=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    train_root = args.train_root or (INTERX_ROOT if args.train_dataset == "interx" else HI4D_ROOT)
    experiment_name = (
        f"mse_act-norm_perm_merge_ELU_{hidden_dim}_{n_layers}"
        f"_{args.train_dataset}_dualhuman_{args.mode}"
    )
    if args.train_dataset == "interx":
        experiment_name += f"_fps-{args.fps_downsample}"
    else:
        experiment_name += f"_window-{window_size}"

    ckpt_dir = str(PROJECT_ROOT / "output" / "trained_models" / "dualhuman" / experiment_name)
    os.makedirs(ckpt_dir, exist_ok=True)

    run = wandb.init(
        project="dualhuman-prior",
        name=experiment_name,
    )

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
    if args.train_dataset == "interx":
        dm = InterXDataModule(
            interx_root=train_root,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            fps_downsample=args.fps_downsample,
            subset_ratio=args.subset_ratio,
            subset_seed=args.seed,
        )
    else:
        dm = Hi4DDataModule(
            hi4d_root=train_root,
            batch_size=args.batch_size,
            include_patterns=("smplx_npz/*.npz",),
            exclude_patterns=EXCLUDE,
            num_workers=args.num_workers,
            seed=args.seed,
            window_size=window_size,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
        )
    dm.setup()
    use_proxemics = args.mode == "proxemics"
    lambda_prox_eff = lambda_prox if use_proxemics else 0.0

    if use_proxemics:
        trans_mean, trans_std, rot6d_mean, rot6d_std = dm.compute_proxemics_stats(device="cpu")
    
    # ------------------------------------------------------------------ #
    
    module = DualHumanModule(
        vposer=vp,
        lr=lr,
        lambda_sym=lambda_sym,
        lambda_prox=lambda_prox_eff,
        latentD=int(vp.latentD),
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        prox_warmup_epochs=args.prox_warmup_epochs,
        prox_detach_pred=args.prox_detach_pred,
    )
    module = module.to(device)
    if use_proxemics:
        module.model.set_proxemics_stats(trans_mean, trans_std, rot6d_mean, rot6d_std)

    print(f"Training mode: {args.mode} (lambda_prox={lambda_prox_eff})")

    u_mean, u_std = compute_u_stats(module, dm.train_dataloader(), device=device, max_batches=50)
    module.model.set_u_stats(u_mean, u_std)

    preinit_actnorm(module, dm.train_dataloader(), device=device, max_batches=2)

    # ------------------------------------------------------------------ #
    # Trainer
    # ------------------------------------------------------------------ #
    callbacks = [
        ModelCheckpoint(
            dirpath=ckpt_dir,
            filename="best-{epoch:03d}-{val/loss_total:.4f}",
            monitor="val/loss_total",
            mode="min",
            save_top_k=1,
        ),
        #EarlyStopping(monitor="val/loss_total", patience=10, mode="min"),
    ]

    wandb_logger = WandbLogger(
        experiment=run,
        save_dir=ckpt_dir,
        log_model="best",
    )

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu" if device == "cuda" else "cpu",
        devices=1,
        callbacks=callbacks,
        log_every_n_steps=10,
        default_root_dir=ckpt_dir,
        logger=wandb_logger,
        gradient_clip_val=args.grad_clip,
        gradient_clip_algorithm="norm",
    )

    trainer.fit(module, datamodule=dm)
    trainer.test(module, datamodule=dm, ckpt_path="best")


if __name__ == "__main__":
    main()