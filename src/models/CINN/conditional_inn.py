import torch
import torch.nn as nn
import torch.nn.functional as F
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

        # self.st_net = ConditionedMLP(
        #     in_dim=dim,
        #     hidden_dim=hidden_dim,
        #     out_dim=2 * dim,
        #     condition_dim=condition_dim,
        # )

        self.st_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 2 * dim)
        )

        # self.scaling_factor = nn.Parameter(torch.zeros(dim))

    def forward(self, x, c):
        x1 = x * self.mask
        x2 = x * (1 - self.mask)

        net_input = torch.cat([x1, c], dim=-1)
        st = self.st_net(net_input) #no FILM

        # st = self.st_net(x1, c) #with FILM
        s, t = st.chunk(2, dim=-1)

        # LSF scaling
        # s_fac = self.scaling_factor.exp().view(1, -1)
        # s = torch.tanh(s / s_fac) * s_fac
        s = torch.tanh(s) # no lsf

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

        st = self.st_net(net_input) # no FILM
        # st = self.st_net(y1, c) # with FILM
        s, t = st.chunk(2, dim=-1)

        #s_fac = self.scaling_factor.exp().view(1, -1)
        #s = torch.tanh(s / s_fac) * s_fac
        s = torch.tanh(s) # no lsf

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

class FiLMLayer(nn.Module):
    def __init__(self, hidden_dim, condition_dim):
        super().__init__()
        self.fc = nn.Linear(condition_dim, 2 * hidden_dim)

    def forward(self, h, c):
        gamma, beta = self.fc(c).chunk(2, dim=-1)
        return h * (1 + gamma) + beta

class ConditionedMLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, condition_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.film1 = FiLMLayer(hidden_dim, condition_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.film2 = FiLMLayer(hidden_dim, condition_dim)
        self.fc3 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x, c):
        h = F.elu(self.film1(self.fc1(x), c))
        h = F.elu(self.film2(self.fc2(h), c))
        return self.fc3(h)

class RealNVP(nn.Module):
    """
    Conditional RealNVP - models p(x | c).

    Forward:  x -> z  (encode to latent, given condition c)
    Inverse:  z -> x  (decode from latent, given condition c)

    Base distribution: z ~ N(0, I)
    """

    def __init__(self, dim, condition_dim, hidden_dim, n_layers, seed=13):
        super().__init__()
        self.dim = dim
        self.condition_dim = condition_dim
        self.layers = nn.ModuleList()

        g = torch.Generator().manual_seed(seed)

        for i in range(n_layers):
            mask = torch.zeros(dim)
            mask[i % 2::2] = 1  # alternate which dim is frozen/active
            self.layers.append(ActNorm(dim))
            self.layers.append(
                AffineCouplingLayer(dim, condition_dim, hidden_dim, mask)
            )

            if i < n_layers - 1:
                perm = torch.randperm(dim, generator=g)
                self.layers.append(Permutation(dim, perm))

    def forward(self, x, c):
        """
        Encode x to latent z, conditioned on c.

        x: [B, dim] - target variable
        c: [B, condition_dim] - condition

        Returns:
          z: [B, dim] - latent representation
          log_det_sum: [B] - log determinant of Jacobian
        """
        log_det_sum = 0
        z = x
        for layer in self.layers:
            z, log_det = layer.forward(z, c)
            log_det_sum += log_det
        return z, log_det_sum

    def inverse(self, z, c):
        """
        Decode latent z to x, conditioned on c.

        z: [B, dim] - latent representation
        c: [B, condition_dim] - condition

        Returns:
          x: [B, dim] - reconstructed variable
          log_det_sum: [B] - log determinant of Jacobian
        """
        log_det_sum = torch.zeros(z.shape[0], device=z.device, dtype=z.dtype)
        x = z
        for layer in reversed(self.layers):
            x, log_det = layer.inverse(x, c)
            log_det_sum += log_det
        return x, log_det_sum

    def log_prob(self, x, c):
        """
        Compute log p(x | c) using change-of-variables.

        log p(x | c) = log p(z) + log |det J|
        where z = forward(x, c) and p(z) = N(0, I)
        """
        z, log_det = self.forward(x, c)
        # log p(z) for standard Gaussian
        log_pz = -0.5 * (z ** 2).sum(dim=1) - 0.5 * self.dim * np.log(2 * np.pi)
        log_px = log_pz + log_det
        return log_px

    def sample(self, c, n_samples=1, temperature=1.0):
        """
        Sample from p(x | c).

        c: [B, condition_dim] - conditioning variable
        n_samples: int - number of samples per condition

        Returns:
          x_samples: [B, n_samples, dim]
          log_prob: [B, n_samples] log probability of each sample under the model
        """
        batch_size = c.shape[0]
        device = c.device

        # Sample z ~ N(0, I)
        z = torch.randn(batch_size, n_samples, self.dim, device=device) * temperature

        c_expanded = c.unsqueeze(1).expand(batch_size, n_samples, self.condition_dim)

        z_flat = z.reshape(batch_size * n_samples, self.dim)
        c_flat = c_expanded.reshape(batch_size * n_samples, self.condition_dim)

        x_flat, log_det_sum = self.inverse(z_flat, c_flat)
        x_samples = x_flat.reshape(batch_size, n_samples, self.dim)

        log_prob_z = -0.5 * (z_flat ** 2).sum(dim=1) - 0.5 * self.dim * np.log(2 * np.pi)
        log_prob = log_prob_z - log_det_sum

        return x_samples, log_prob.reshape(batch_size, n_samples)
