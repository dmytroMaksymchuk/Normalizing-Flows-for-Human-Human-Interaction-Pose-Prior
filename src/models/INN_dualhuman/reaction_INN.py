import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(42)


class ActNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(dim))
        self.bias      = nn.Parameter(torch.zeros(dim))
        self.register_buffer("initialized", torch.tensor(False))

    def forward(self, x, c=None):
        if not self.initialized:
            assert x.shape[0] > 1, (
                "ActNorm must be initialized on a multi-sample batch during training, "
                f"got batch size {x.shape[0]}."
            )
            with torch.no_grad():
                self.bias.data      = -x.mean(0)
                self.log_scale.data = -x.std(0).clamp(min=1e-6).log()
            self.initialized.fill_(True)
        y       = (x + self.bias) * self.log_scale.exp()
        log_det = self.log_scale.sum().expand(x.shape[0])
        return y, log_det

    def inverse(self, y, c=None):
        x       = y * (-self.log_scale).exp() - self.bias
        log_det = -self.log_scale.sum().expand(y.shape[0])
        return x, log_det


class Permutation(nn.Module):
    def __init__(self, dim, perm=None):
        super().__init__()
        if perm is None:
            perm = torch.randperm(dim)
        self.register_buffer("perm",     perm)
        self.register_buffer("inv_perm", torch.argsort(perm))

    def forward(self, x, c=None):
        log_det = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        return x[:, self.perm], log_det

    def inverse(self, y, c=None):
        log_det = torch.zeros(y.shape[0], device=y.device, dtype=y.dtype)
        return y[:, self.inv_perm], log_det


class AffineCouplingLayer(nn.Module):
    """
    Unconditional Affine Coupling Layer (no condition c).
    Uses a merged st_net with ELU activations and tanh scale stabilization.
    """

    def __init__(self, dim, hidden_dim, mask=None):
        super().__init__()
        self.dim = dim

        if mask is None:
            mask = torch.zeros(dim)
            mask[::2] = 1
        self.register_buffer('mask', mask)

        self.st_net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 2 * dim),
        )

    def forward(self, x, c=None):
        x1 = x * self.mask
        x2 = x * (1 - self.mask)

        st   = self.st_net(x1)
        s, t = st.chunk(2, dim=-1)
        s    = torch.tanh(s) * (1 - self.mask)
        t    = t              * (1 - self.mask)

        y               = x1 + x2 * torch.exp(s) + t
        log_det_jacobian = torch.sum(s, dim=1)
        return y, log_det_jacobian

    def inverse(self, y, c=None):
        y1 = y * self.mask
        y2 = y * (1 - self.mask)

        st   = self.st_net(y1)
        s, t = st.chunk(2, dim=-1)
        s    = torch.tanh(s) * (1 - self.mask)
        t    = t              * (1 - self.mask)

        x               = y1 + (y2 - t) * torch.exp(-s)
        log_det_jacobian = -torch.sum(s, dim=1)
        return x, log_det_jacobian


class RealNVP(nn.Module):
    """
    Unconditional RealNVP — models p(x) with no conditioning.

    Layer order per block: ActNorm -> AffineCoupling -> Permutation (except last)
    """

    def __init__(self, dim, hidden_dim, n_layers, seed=13):
        super().__init__()
        self.dim    = dim
        self.layers = nn.ModuleList()

        g = torch.Generator().manual_seed(seed)

        for i in range(n_layers):
            mask = torch.zeros(dim)
            mask[i % 2::2] = 1
            self.layers.append(ActNorm(dim))
            self.layers.append(AffineCouplingLayer(dim, hidden_dim, mask))
            if i < n_layers - 1:
                perm = torch.randperm(dim, generator=g)
                self.layers.append(Permutation(dim, perm))

    def forward(self, x, c=None):
        log_det_sum = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        z = x
        for layer in self.layers:
            z, log_det = layer.forward(z)
            log_det_sum = log_det_sum + log_det
        return z, log_det_sum

    def inverse(self, z, c=None):
        log_det_sum = torch.zeros(z.shape[0], device=z.device, dtype=z.dtype)
        x = z
        for layer in reversed(self.layers):
            x, log_det = layer.inverse(x)
            log_det_sum = log_det_sum + log_det
        return x, log_det_sum

    def log_prob(self, x):
        z, log_det = self.forward(x)
        log_pz = -0.5 * (z ** 2).sum(dim=1) - 0.5 * self.dim * np.log(2 * np.pi)
        return log_pz + log_det
