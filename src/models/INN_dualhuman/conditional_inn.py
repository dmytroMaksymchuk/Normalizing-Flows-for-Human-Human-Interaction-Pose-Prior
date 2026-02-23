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

        # The mask decides which part of the input stays unchanged
        if mask is None:
            mask = torch.zeros(dim)
            mask[::2] = 1  # alternate [1, 0, 1, 0, ...]
        self.register_buffer('mask', mask)

        # Networks now take both masked input AND condition
        input_dim = dim + condition_dim

        self.scale_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim),
            nn.Tanh()  # to keep scale values small
        )

        self.translate_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim)
        )

    def forward(self, x, c):
        """
        x: [B, dim] - the variable to transform
        c: [B, condition_dim] - the conditioning variable
        """
        # Split input into two parts
        x1 = x * self.mask
        x2 = x * (1 - self.mask)

        # Concatenate frozen part with condition
        net_input = torch.cat([x1, c], dim=-1)

        s = self.scale_net(net_input) * (1 - self.mask)
        t = self.translate_net(net_input) * (1 - self.mask)

        y1 = x1
        y2 = x2 * torch.exp(s) + t
        y = y1 + y2

        log_det_jacobian = torch.sum(s, dim=1)
        return y, log_det_jacobian

    def inverse(self, y, c):
        """
        Inverse transformation, also conditioned on c.
        """
        y1 = y * self.mask
        y2 = y * (1 - self.mask)

        # Concatenate frozen part with condition
        net_input = torch.cat([y1, c], dim=-1)

        s = self.scale_net(net_input) * (1 - self.mask)
        t = self.translate_net(net_input) * (1 - self.mask)

        x1 = y1
        x2 = (y2 - t) * torch.exp(-s)
        x = x1 + x2

        log_det_jacobian = -torch.sum(s, dim=1)
        return x, log_det_jacobian


class RealNVP(nn.Module):
    """
    Conditional RealNVP - models p(x | c).

    Forward:  x -> z  (encode to latent, given condition c)
    Inverse:  z -> x  (decode from latent, given condition c)

    Base distribution: z ~ N(0, I)
    """

    def __init__(self, dim, condition_dim, hidden_dim, n_layers):
        super().__init__()
        self.dim = dim
        self.condition_dim = condition_dim
        self.layers = nn.ModuleList()

        for i in range(n_layers):
            mask = torch.zeros(dim)
            mask[i % 2::2] = 1  # alternate which dim is frozen/active
            self.layers.append(
                AffineCouplingLayer(dim, condition_dim, hidden_dim, mask)
            )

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
        log_det_sum = 0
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

    def sample(self, c, n_samples=1):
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
        z = torch.randn(batch_size, n_samples, self.dim, device=device)

        c_expanded = c.unsqueeze(1).expand(batch_size, n_samples, self.condition_dim)

        z_flat = z.reshape(batch_size * n_samples, self.dim)
        c_flat = c_expanded.reshape(batch_size * n_samples, self.condition_dim)

        x_flat, log_det_sum = self.inverse(z_flat, c_flat)
        x_samples = x_flat.reshape(batch_size, n_samples, self.dim)

        log_prob_z = -0.5 * (z_flat ** 2).sum(dim=1) - 0.5 * self.dim * np.log(2 * np.pi)
        log_prob = log_prob_z - log_det_sum

        return x_samples, log_prob.reshape(batch_size, n_samples)
