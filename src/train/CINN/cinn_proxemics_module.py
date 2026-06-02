import torch
from .base_module import BaseReactionPriorModule
from models.CINN.cinn_proxemic_prior import ReactionPrior, reaction_prior_loss


class CINNProxemicsModule(BaseReactionPriorModule):
    """
        Joint p(z_B, d_rel, r_rel | z_A).
    Batch is expected to unpack as:
      poseA, poseB, goA, goB, trA, trB, betasA, betasB, frame_ids
    where goA/goB are [B, 3, 3] rotation matrices.
    """
    
    use_cond_encoder: bool = None
    use_cond_base: str = None
    hidden_dim: int = None
    n_layers: int = None

    def __init__(
        self,
        vposer,
        lr: float = 1e-4,
        lambda_sym: float = 1.0,
        use_cond_encoder: bool = True,
        use_cond_base: str = "mlp",
        n_layers: int = 8,
        hidden_dim: int = 128,
        **kwargs,
    ):
        super().__init__(
            vposer=vposer,
            lr=lr,
            lambda_sym=lambda_sym,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            use_cond_encoder=use_cond_encoder,
            use_cond_base=use_cond_base,
            **kwargs,
        )

        self.use_cond_encoder = use_cond_encoder
        self.use_cond_base = use_cond_base
        self.n_layers = n_layers
        self.hidden_dim = hidden_dim

    def build_model(
        self,
        latentD,
        hidden_dim: int | None = None,
        n_layers: int | None = None,
        use_cond_encoder: bool | None = None,
        use_cond_base: str | None = None,
        **kwargs,
    ):
        # Default parameter values can't reference `self` at function definition
        # time. Resolve None -> instance attributes at call time.
        if hidden_dim is None:
            hidden_dim = self.hidden_dim
        if n_layers is None:
            n_layers = self.n_layers
        if use_cond_encoder is None:
            use_cond_encoder = self.use_cond_encoder
        if use_cond_base is None:
            use_cond_base = self.use_cond_base

        return ReactionPrior(
            vposer=self.vposer,
            latentD=latentD,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            use_cond_encoder=use_cond_encoder,
            use_cond_base=use_cond_base,
        )

    def on_after_batch_transfer(self, batch, dataloader_idx):
        return batch

    def training_step(self, batch, batch_idx):
        loss, logs = self.forward_pass(batch)
        merged = {f"train/{k}": v for k, v in logs.items()}



        self.log_dict(
            merged,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch.poseA.shape[0],
        )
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