import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np

device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(42)


class AffineCouplingLayer(nn.Module):
    """
    Conditional Affine Coupling Layer.

    Now accepts a condition `c` which is concatenated to the masked input
    before computing scale and translate functions.
    """

    def __init__(self, dim, condition_dim, hidden_dim, mask=None):
        super().__init__()
        self.dim = dim
        self.condition_dim = condition_dim

        if mask is None:
            mask = torch.zeros(dim)
            mask[::2] = 1
        self.register_buffer('mask', mask)

        input_dim = dim + condition_dim


        self.st_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 2 * dim)
        )


    def forward(self, x, c):
        x1 = x * self.mask
        x2 = x * (1 - self.mask)

        net_input = torch.cat([x1, c], dim=-1)
        st = self.st_net(net_input) 

        s, t = st.chunk(2, dim=-1)

        s = torch.tanh(s)

        s = s * (1 - self.mask)
        t = t * (1 - self.mask)

        y1 = x1
        y2 = x2 * torch.exp(s) + t
        y = y1 + y2

        log_det_jacobian = torch.sum(s, dim=1)
        return y, log_det_jacobian

    def inverse(self, y, c):
        y1 = y * self.mask
        y2 = y * (1 - self.mask)

        net_input = torch.cat([y1, c], dim=-1)

        st = self.st_net(net_input)
        s, t = st.chunk(2, dim=-1)

        s = torch.tanh(s) 

        s = s * (1 - self.mask)
        t = t * (1 - self.mask)

        x1 = y1
        x2 = (y2 - t) * torch.exp(-s)
        x = x1 + x2

        log_det_jacobian = -torch.sum(s, dim=1)
        return x, log_det_jacobian

class Permutation(nn.Module):
    def __init__(self, dim, perm=None):
        super().__init__()
        if perm is None:
            perm = torch.randperm(dim)
        self.register_buffer("perm", perm)
        self.register_buffer("inv_perm", torch.argsort(perm))

    def forward(self, x, c=None):
        y = x[:, self.perm]
        log_det = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        return y, log_det

    def inverse(self, y, c=None):
        x = y[:, self.inv_perm]
        log_det = torch.zeros(y.shape[0], device=y.device, dtype=y.dtype)
        return x, log_det


class ActNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(dim))
        self.bias      = nn.Parameter(torch.zeros(dim))
        self.register_buffer("initialized", torch.tensor(False))

    def forward(self, x, c=None):
        if not self.initialized:
            # This path should only ever run during the first training batch
            assert x.shape[0] > 1, (
                "ActNorm must be initialized on a multi-sample batch during training, "
                f"got batch size {x.shape[0]}."
            )
            with torch.no_grad():
                self.bias.data      = -x.mean(0)
                self.log_scale.data = -x.std(0).clamp(min=1e-6).log()
            self.initialized.fill_(True)

        y = (x + self.bias) * self.log_scale.exp()
        log_det = self.log_scale.sum().expand(x.shape[0])
        return y, log_det

    def inverse(self, y, c=None):
        x = y * (-self.log_scale).exp() - self.bias
        log_det = -self.log_scale.sum().expand(y.shape[0])
        return x, log_det

class RealNVP(nn.Module):
    """
    Conditional RealNVP - models p(x | c).

    Forward:  x -> z  (encode to latent, given condition c)
    Inverse:  z -> x  (decode from latent, given condition c)

    Base distribution: z ~ N(0, I)
    """

    def __init__(
        self,
        dim,
        condition_dim,
        hidden_dim,
        n_layers,
        seed=13,
        use_cond_encoder=True,
        use_cond_base="mlp" # options: none, linear, mlp
    ):
        super().__init__()
        self.dim = dim
        self.condition_dim = condition_dim
        self.use_cond_encoder = bool(use_cond_encoder)
        self.use_cond_base = use_cond_base
        
        # Optional context network g(c) -> h for conditional coupling.
        # When disabled (legacy mode), h == c.
        if self.use_cond_encoder:
            self.cond_encoder = nn.Sequential(
                nn.Linear(condition_dim, hidden_dim),
                nn.ELU(),
                nn.Linear(hidden_dim, self.condition_dim),
                nn.ELU(),
            )
        else:
            self.cond_encoder = nn.Identity()

        # Optional conditional Gaussian base p(z|c).
        if self.use_cond_base == "linear":
            self.base_head = nn.Linear(self.condition_dim, 2 * dim)
        elif self.use_cond_base == "mlp":
            self.base_head = nn.Sequential(
                nn.Linear(self.condition_dim, hidden_dim),
                nn.ELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ELU(),
                nn.Linear(hidden_dim, 2 * dim)
            )
        else:
            self.base_head = None
        
        self.layers = nn.ModuleList()
        g = torch.Generator().manual_seed(seed)

        for i in range(n_layers):
            mask = torch.zeros(dim)
            mask[i % 2::2] = 1  # alternate which dim is frozen/active
            self.layers.append(ActNorm(dim))
            self.layers.append(
                AffineCouplingLayer(dim, self.condition_dim, hidden_dim, mask)
            )

            if i < n_layers - 1:
                perm = torch.randperm(dim, generator=g)
                self.layers.append(Permutation(dim, perm))

    def forward(self, x, c):
        h = self._cond_features(c)
        log_det_sum = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        z = x
        for layer in self.layers:
            z, log_det = layer.forward(z, h)
            log_det_sum += log_det
        log_pz = self._log_prob_cond_base(z, h)
        return z, log_pz + log_det_sum

    def inverse(self, z, c):
        h = self._cond_features(c)
        log_det_sum = torch.zeros(z.shape[0], device=z.device, dtype=z.dtype)
        x = z
        for layer in reversed(self.layers):
            x, log_det = layer.inverse(x, h)
            log_det_sum += log_det
        return x, log_det_sum

    def log_prob(self, x, c):
        h = self._cond_features(c)
        z = x
        log_det_sum = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        for layer in self.layers:
            z, log_det = layer.forward(z, h)
            log_det_sum += log_det
        log_pz = self._log_prob_cond_base(z, h)
        return log_pz + log_det_sum

    def sample(self, c, n_samples=1, temperature=1.0, custom_mu=None):
        B = c.shape[0]
        h = self._cond_features(c)  # [B, cond_dim]

        if custom_mu is not None:
            mu = custom_mu
            log_sigma = torch.ones_like(mu) * np.log(temperature)
            mu_base, log_sigma_base = self._base_stats(h)
            print(f"Difference between custom_mu and base mu: {(mu - mu_base).abs().mean().item():.4f}")

        else:
            mu, log_sigma = self._base_stats(h)  # [B, dim], [B, dim]
            
        mu = mu.unsqueeze(1).expand(B, n_samples, self.dim)
        log_sigma = log_sigma.unsqueeze(1).expand(B, n_samples, self.dim)

        eps = torch.randn(B, n_samples, self.dim, device=c.device) * temperature
        z = mu + torch.exp(log_sigma) * eps

        h_expanded = h.unsqueeze(1).expand(B, n_samples, self.condition_dim)
        z_flat = z.reshape(B * n_samples, self.dim)
        h_flat = h_expanded.reshape(B * n_samples, self.condition_dim)

        # decode with h directly through layers
        x = z_flat
        log_det_sum = torch.zeros(B * n_samples, device=c.device, dtype=c.dtype)
        for layer in reversed(self.layers):
            x, log_det = layer.inverse(x, h_flat)
            log_det_sum += log_det

        x_samples = x.reshape(B, n_samples, self.dim)

        # inverse() accumulates log|det(dx/dz)|, so subtract it to get log p(x|c)
        # via log p(x|c) = log p(z|c) - log|det(dx/dz)|.
        z_flat_for_lp = z.reshape(B * n_samples, self.dim)
        log_pz = self._log_prob_cond_base(z_flat_for_lp, h_flat)
        log_prob = log_pz - log_det_sum

        return x_samples, log_prob.reshape(B, n_samples)

    def _cond_features(self, c):
        return self.cond_encoder(c)
    
    def _base_stats(self, h):
        if not self.use_cond_base or self.base_head is None:
            mu = torch.zeros(h.shape[0], self.dim, device=h.device, dtype=h.dtype)
            log_sigma = torch.zeros_like(mu)
            return mu, log_sigma

        mu, log_sigma = self.base_head(h).chunk(2, dim=-1)
        # print(f"Base stats - mu mean: {mu.mean().item():.4f}, log_sigma mean: {log_sigma.mean().item():.4f}")
        log_sigma = torch.clamp(log_sigma, min=-7.0, max=5.0)
        return mu, log_sigma
    
    def _log_prob_cond_base(self, z, h):
        mu, log_sigma = self._base_stats(h)
        inv_sigma = torch.exp(-log_sigma)
        eps = (z - mu) * inv_sigma
        log_p = -0.5 * (eps ** 2 + np.log(2 * np.pi)).sum(dim=1) - log_sigma.sum(dim=1)
        return log_p