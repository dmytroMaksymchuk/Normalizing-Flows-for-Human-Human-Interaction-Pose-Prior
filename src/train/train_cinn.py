import argparse
import os
import sys
from pathlib import Path
_THIS_FILE = Path(__file__).resolve()
_SRC_ROOT = _THIS_FILE.parents[1]
_PROJECT_ROOT = _THIS_FILE.parents[2]
for _p in (str(_PROJECT_ROOT), str(_SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ["WANDB_DEBUG"] = "true"
os.environ["WANDB_CORE_DEBUG"] = "true"
os.environ["WANDB__SERVICE_WAIT"] = "300"


hidden_dim = 128
n_layers = 8
use_cond_encoder = True
use_cond_base = "linear"  # options: none, linear, mlp
window_size = 30

import wandb
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import WandbLogger

from external.human_body_prior.tools.model_loader import load_model
from external.human_body_prior.models.vposer_model import VPoser

from train.CINN.hi4d_datamodule import Hi4DDataModule
from train.CINN.interx_datamodule import InterXDataModule
from train.CINN.cinn_proxemics_module import CINNProxemicsModule
from train.CINN.cinn_pose_only_module import CINNPoseOnlyModule
from train.callbacks.visualization import VisualizationCallback


PROJECT_ROOT = _PROJECT_ROOT

VPOSER_DIR  = str(PROJECT_ROOT / "external" / "vposer" / "V02_05")
SMPLX_NPZ   = str(PROJECT_ROOT / "external" / "smplx_repo" / "models" / "smplx" / "SMPLX_NEUTRAL.npz")
HI4D_ROOT   = r"E://TUDelft/Thesis/Hi4D"
INTERX_ROOT = str(PROJECT_ROOT / "external" / "Inter-X-dataset")
OUT_VIS_DIR = str(PROJECT_ROOT / "output" / "debug_CINN_proxemics")
CKPT_DIR = None

SEED = 13


EXCLUDE = ()
INCLUDE_AUGMENTED_AFTER_SPLIT = False

torch.set_float32_matmul_precision("medium")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dataset", choices=("hi4d", "interx"), default="hi4d")
    parser.add_argument("--mode", choices=("proxemics", "pose_only"), default="proxemics")
    parser.add_argument("--train-root", type=str, default=None)
    parser.add_argument("--eval-root", type=str, default=None)
    parser.add_argument(
        "--resume-ckpt",
        type=str,
        default=None,
        help="Resume from checkpoint path, or use 'last' / 'best' inside CKPT_DIR",
    )
    parser.add_argument("--window-size", type=int, default=window_size)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--fps-downsample", type=int, default=4, help="Downsample Inter-X from 120fps (e.g., 4 -> 30fps)")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    return parser


def main():
    args = build_parser().parse_args()

    experiment_name = (
        f"{args.mode}_cond-{use_cond_base}_{hidden_dim}_{n_layers}_"
        f"window-{args.window_size}_cinn"
    )
    ckpt_root = "cinn_proxemics" if args.mode == "proxemics" else "cinn_pose_only"
    global CKPT_DIR
    CKPT_DIR = str(PROJECT_ROOT / "output" / "trained_models" / ckpt_root / experiment_name)
    os.makedirs(CKPT_DIR, exist_ok=True)

    ckpt_path = None
    if args.resume_ckpt:
        if args.resume_ckpt == "last":
            candidate = Path(CKPT_DIR) / "last.ckpt"
            if candidate.exists():
                ckpt_path = str(candidate)
            else:
                print(f"[WARN] --resume-ckpt=last but file not found: {candidate}")
        elif args.resume_ckpt == "best":
            best_candidates = sorted(Path(CKPT_DIR).glob("best-*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
            if best_candidates:
                ckpt_path = str(best_candidates[0])
            else:
                print(f"[WARN] --resume-ckpt=best but no best-*.ckpt found in {CKPT_DIR}")
        else:
            candidate = Path(args.resume_ckpt)
            if candidate.exists():
                ckpt_path = str(candidate)
            else:
                print(f"[WARN] --resume-ckpt path not found: {candidate}")

    if ckpt_path:
        print(f"Resuming from checkpoint: {ckpt_path}")

    # Initialize W&B run (only once per actual training)
    run = wandb.init(
        project="cinn-proxemics",
        name=experiment_name,
    )

    pl.seed_everything(args.seed, workers=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    os.makedirs(OUT_VIS_DIR, exist_ok=True)

    vp, _ = load_model(
        VPOSER_DIR, model_code=VPoser,
        remove_words_in_model_weights="vp_model.",
        disable_grad=True,
    )
    vp = vp.to(device)

    train_root = args.train_root or (INTERX_ROOT if args.train_dataset == "interx" else HI4D_ROOT)
    eval_root = args.eval_root or (train_root if args.train_dataset == "interx" else HI4D_ROOT)

    if args.train_dataset == "interx":
        dm = InterXDataModule(
            interx_root=train_root,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            fps_downsample=args.fps_downsample,
        )
        eval_dm = InterXDataModule(
            interx_root=eval_root,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            fps_downsample=args.fps_downsample,
        )
    else:
        dm = Hi4DDataModule(
            hi4d_root=train_root,
            batch_size=args.batch_size,
            include_patterns=("smplx_npz/*.npz",),
            include_augmented_after_split=INCLUDE_AUGMENTED_AFTER_SPLIT,
            exclude_patterns=EXCLUDE,
            num_workers=args.num_workers,
            seed=args.seed,
            window_size=args.window_size,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
        )
        eval_dm = Hi4DDataModule(
            hi4d_root=eval_root,
            batch_size=args.batch_size,
            include_patterns=("smplx_npz/*.npz",),
            include_augmented_after_split=False,
            exclude_patterns=EXCLUDE,
            num_workers=args.num_workers,
            seed=args.seed,
            window_size=args.window_size,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
        )
    dm.setup()
    if eval_root != train_root:
        eval_dm.setup()
    else:
        eval_dm = dm  # Reuse same datamodule if same root

    if args.mode == "proxemics":
        trans_mean, trans_std, rot6d_mean, rot6d_std = dm.compute_proxemics_stats(device=device)
        print(
            "Trans_mean:", trans_mean,
            "trans_std:", trans_std,
            "rot6d_mean:", rot6d_mean,
            "rot6d_std:", rot6d_std,
        )

        module = CINNProxemicsModule(
            vposer=vp,
            lr=1e-4,
            lambda_sym=1.0,
            latentD=int(vp.latentD),
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            use_cond_encoder=use_cond_encoder,
            use_cond_base=use_cond_base,
        )
        module.model.set_proxemics_stats(trans_mean, trans_std, rot6d_mean, rot6d_std)
    else:
        module = CINNPoseOnlyModule(
            vposer=vp,
            lr=1e-4,
            lambda_sym=1.0,
            latentD=int(vp.latentD),
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            use_cond_encoder=use_cond_encoder,
            use_cond_base=use_cond_base,
        )

    callbacks = [
        ModelCheckpoint(
            dirpath=CKPT_DIR,
            filename="best-{epoch:03d}-{val/loss_total:.4f}",
            monitor="val/loss_total",
            mode="min",
            save_top_k=-1,
            save_last=True,
        ),
        EarlyStopping(monitor="val/loss_total", patience=10, mode="min"),
    ]

    wandb_logger = WandbLogger(
        experiment=run,
        save_dir=CKPT_DIR,
        log_model="best",  # uploads checkpoints to wandb
    )

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu" if device == "cuda" else "cpu",
        devices=1,
        callbacks=callbacks,
        log_every_n_steps=10,
        default_root_dir=CKPT_DIR,
        logger=wandb_logger,
    )

    if args.mode == "proxemics":
        print(
            "trans_mean:", trans_mean,
            "trans_std:", trans_std,
            "rot6d_mean:", rot6d_mean,
            "rot6d_std:", rot6d_std,
        )

    trainer.fit(module, datamodule=dm, ckpt_path=ckpt_path)
    trainer.test(module, datamodule=eval_dm, ckpt_path="best")


if __name__ == "__main__":
    main()
