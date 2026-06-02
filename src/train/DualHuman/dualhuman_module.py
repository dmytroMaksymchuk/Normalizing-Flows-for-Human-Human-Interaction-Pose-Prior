import torch
from train.CINN.base_module import BaseReactionPriorModule
from models.INN_dualhuman.dualhuman_prior import ReactionPrior, reaction_prior_loss


class DualHumanModule(BaseReactionPriorModule):
    """
    Lightning module for the unconditional DualHuman reaction prior.

    Models an invertible mapping F: u_A <-> u_B, where
        u = [mu, log_sigma]  (VPoser Gaussian latent, dim = 2 * latentD).

    Batch fields used:
        poseA, poseB : [B, 21, 3] body poses in VPoser format
        trA, trB     : [B, 3]     root translations
        goA, goB     : [B, 3]     root orientations (axis-angle)
    """

    def build_model(self, latentD, hidden_dim=128, n_layers=8, **_):
        return ReactionPrior(
            vposer=self.vposer,
            latentD=latentD,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
        )

    def _prox_lambda(self) -> float:
        warmup_epochs = getattr(self.hparams, "prox_warmup_epochs", 0) or 0
        if warmup_epochs <= 0:
            return self.hparams.lambda_prox
        progress = min(1.0, (self.current_epoch + 1) / float(warmup_epochs))
        return self.hparams.lambda_prox * progress

    def forward_pass(self, batch):
        poseA = batch.poseA.to(self.device)
        poseB = batch.poseB.to(self.device)
        trA = batch.trA.to(self.device)
        trB = batch.trB.to(self.device)
        goA = batch.goA.to(self.device)
        goB = batch.goB.to(self.device)

        if goA.dim() == 3 and goA.shape[1] == 1:
            goA = goA.squeeze(1)
        if goB.dim() == 3 and goB.shape[1] == 1:
            goB = goB.squeeze(1)

        detach_prox_pred = getattr(self.hparams, "prox_detach_pred", False)
        out = self.model(
            poseA,
            poseB,
            trA,
            goA,
            trB,
            goB,
            detach_prox_pred=detach_prox_pred,
        )
        loss, logs = reaction_prior_loss(
            out,
            lambda_sym=self.hparams.lambda_sym,
            lambda_prox=self._prox_lambda(),
            latentD=self.hparams.latentD,  
        )

        with torch.no_grad():
            logs.update({
                "prox_lambda": float(self._prox_lambda()),
                "uA_std": out["uA"].std().item(),
                "uB_std": out["uB"].std().item(),
                "uB_pred_std": out["uB_pred"].std().item(),
                "uA_pred_std": out["uA_pred"].std().item(),
                "prox_target_std": out["prox_target_AB"].std().item(),
                "prox_pred_std": out["prox_pred_AB_norm"].std().item(),
                "prox_target_min": out["prox_target_AB"].min().item(),
                "prox_target_max": out["prox_target_AB"].max().item(),
                "prox_pred_min": out["prox_pred_AB_norm"].min().item(),
                "prox_pred_max": out["prox_pred_AB_norm"].max().item(),
                "prox_pred_finite": float(torch.isfinite(out["prox_pred_AB_norm"]).all().item()),
                "u_pred_finite": float(torch.isfinite(out["uB_pred"]).all().item()),
            })

        return loss, logs

    @torch.no_grad()
    def sample(self, poseA, temperature: float = 1.0):
        return self.model.sample_reaction(poseA, temperature=temperature)

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.model.parameters(),
            lr=self.hparams.lr,
            weight_decay=1e-4,
        )

    def _print_epoch_metrics(self, prefix: str) -> None:
        if not getattr(self.trainer, "is_global_zero", True):
            return
        metrics = self.trainer.callback_metrics
        keys = [k for k in metrics.keys() if k.startswith(prefix)]
        if not keys:
            return
        parts = []
        for key in sorted(keys):
            val = metrics.get(key)
            if val is None:
                continue
            try:
                val_f = float(val)
            except Exception:
                continue
            parts.append(f"{key}={val_f:.4f}")
        if parts:
            epoch = int(self.current_epoch)
            print(f"[Epoch {epoch:03d}] " + " ".join(parts))

    def on_train_epoch_end(self) -> None:
        self._print_epoch_metrics("train/")

    def on_validation_epoch_end(self) -> None:
        self._print_epoch_metrics("val/")
