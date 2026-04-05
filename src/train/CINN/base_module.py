from abc import abstractmethod
import torch
import pytorch_lightning as pl


class BaseReactionPriorModule(pl.LightningModule):
    """
    Abstract base for all ReactionPrior variants.
    Subclasses only need to implement:
      - build_model()   -> nn.Module with a .flow attribute
      - forward_pass()  -> returns (loss, logs) dict from a batch
      - sample()        -> for visualization callbacks
    """

    def __init__(self, vposer, lr: float = 1e-4, lambda_sym: float = 1.0, **kwargs):
        super().__init__()
        self.save_hyperparameters(ignore=["vposer"])
        self.vposer = vposer
        self.vposer.eval()
        for p in self.vposer.parameters():
            p.requires_grad = False

        self.model = self.build_model(**kwargs)

    @abstractmethod
    def build_model(self, **kwargs):
        """Instantiate and return the model (e.g. ReactionPrior)."""
        ...

    @abstractmethod
    def forward_pass(self, batch) -> tuple[torch.Tensor, dict]:
        """
        Takes a raw batch, runs the model, returns (loss, logs).
        All model-specific unpacking lives here.
        """
        ...

    def training_step(self, batch, batch_idx):
        loss, logs = self.forward_pass(batch)
        self.log_dict({f"train/{k}": v for k, v in logs.items()},
                      on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, logs = self.forward_pass(batch)
        self.log_dict({f"val/{k}": v for k, v in logs.items()},
                      on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        loss, logs = self.forward_pass(batch)
        self.log_dict({f"test/{k}": v for k, v in logs.items()},
                      on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.model.flow.parameters(),
                                lr=self.hparams.lr)
