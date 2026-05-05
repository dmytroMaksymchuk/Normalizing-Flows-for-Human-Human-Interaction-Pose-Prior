import torch
from external.human_body_prior.body_model.body_model import BodyModel
from .base_module import BaseReactionPriorModule
from models.CINN.cinn_proxemic_prior import ReactionPrior, reaction_prior_loss
from .online_contact_augmentor import OnlineContactAugmentor


class CINNProxemicsModule(BaseReactionPriorModule):
    """
    Joint p(z_B, d_rel, r_rel | z_A).
    Batch is expected to unpack as:
      poseA, poseB, goA, goB, trA, trB, betasA, betasB, frame_ids
    where goA/goB are [B, 3, 3] rotation matrices.
    """

    def __init__(
        self,
        vposer,
        lr: float = 1e-4,
        lambda_sym: float = 1.0,
        online_aug_enabled: bool = False,
        smplx_npz_path: str | None = None,
        online_aug_config: dict | None = None,
        **kwargs,
    ):
        super().__init__(vposer=vposer, lr=lr, lambda_sym=lambda_sym, **kwargs)

        self.online_aug_enabled = bool(online_aug_enabled)
        self.online_augmentor = None
        self._last_aug_logs = None
        if self.online_aug_enabled:
            if not smplx_npz_path:
                raise ValueError("smplx_npz_path must be provided when online_aug_enabled=True")

            vp_device = next(self.vposer.parameters()).device

            body_model = BodyModel(
                bm_fname=smplx_npz_path,
                num_betas=int(kwargs.get("num_betas", 16)),
            ).to(vp_device).eval()
            for p in body_model.parameters():
                p.requires_grad = False

            self.online_augmentor = OnlineContactAugmentor(
                vposer=self.vposer,
                body_model=body_model,
                **(online_aug_config or {}),
            )

    def build_model(
        self,
        latentD,
        hidden_dim=256,
        n_layers=8,
        use_cond_encoder=False,
        use_cond_base=False,
        **_,
    ):
        return ReactionPrior(
            vposer=self.vposer,
            latentD=latentD,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            use_cond_encoder=use_cond_encoder,
            use_cond_base=use_cond_base,
        )

    def on_after_batch_transfer(self, batch, dataloader_idx):
        if not self.training or not self.online_aug_enabled or self.online_augmentor is None:
            return batch

        batch, aug_logs = self.online_augmentor(batch=batch, global_step=int(self.global_step))
        self._last_aug_logs = aug_logs
        return batch

    def training_step(self, batch, batch_idx):
        loss, logs = self.forward_pass(batch)
        merged = {f"train/{k}": v for k, v in logs.items()}

        if self._last_aug_logs is not None:
            merged.update({f"train_aug/{k}": v for k, v in self._last_aug_logs.items()})

        self.log_dict(
            merged,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch.poseA.shape[0],
        )
        self._last_aug_logs = None
        return loss

    def forward_pass(self, batch):
        poseA = batch.poseA.to(self.device)
        poseB = batch.poseB.to(self.device)
        goA = batch.goA.to(self.device)
        goB = batch.goB.to(self.device)
        trA = batch.trA.to(self.device)
        trB = batch.trB.to(self.device)
        out = self.model(poseA, poseB, trA, goA, trB, goB)
        return reaction_prior_loss(out, lambda_sym=self.hparams.lambda_sym)

    @torch.no_grad()
    def sample(self, poseA, trans_A, rot_A, n_samples=1):
        return self.model.sample_reaction(poseA, trans_A, rot_A,
                                          n_samples=n_samples)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=1e-4, weight_decay=1e-4)
        return optimizer