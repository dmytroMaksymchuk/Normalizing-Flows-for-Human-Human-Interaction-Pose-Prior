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
    def __init__(self, dim, hidden_dim, mask=None):
        super().__init__()
        self.dim = dim

        # The mask decides which part of the input stays unchanged
        if mask is None:
            mask = torch.zeros(dim)
            mask[::2] = 1  # alternate [1, 0, 1, 0, ...]
        self.register_buffer('mask', mask)  # telling pytorch that this is not a learnable parameter

        self.scale_net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim),
            nn.Tanh()  # to keep scale values small
        )

        self.translate_net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim)
        )

    def forward(self, x):
        # Split input into two parts
        x1 = x * self.mask
        x2 = x * (1 - self.mask)

        s = self.scale_net(x1) * (1 - self.mask)
        t = self.translate_net(x1) * (1 - self.mask)

        y1 = x1
        y2 = x2 * torch.exp(s) + t

        y = y1 + y2
        log_det_jacobian = torch.sum(s, dim=1)

        return y, log_det_jacobian

    def inverse(self, y):
        y1 = y * self.mask
        y2 = y * (1 - self.mask)

        s = self.scale_net(y1) * (1 - self.mask)
        t = self.translate_net(y1) * (1 - self.mask)

        x1 = y1
        x2 = (y2 - t) * torch.exp(-s)

        x = x1 + x2
        log_det_jacobian = -torch.sum(s, dim=1)

        return x, log_det_jacobian


class RealNVP(nn.Module):
    def __init__(self, dim, hidden_dim, n_layers):
        super().__init__()

        self.dim = dim
        self.layers = nn.ModuleList()

        for i in range(n_layers):
            mask = torch.zeros(dim)
            mask[i % 2::2] = 1  # alternate which dim is frozen/active
            self.layers.append(AffineCouplingLayer(dim, hidden_dim, mask))

    def forward(self, x):
        log_det_sum = 0
        z = x
        for layer in self.layers:
            z, log_det = layer.forward(z)
            log_det_sum += log_det

        return z, log_det_sum

    def inverse(self, z):
        log_det_sum = 0
        x = z
        for layer in reversed(self.layers):
            x, log_det = layer.inverse(x)
            log_det_sum += log_det
        return x, log_det_sum

    def log_prob(self, x):
        z, log_det = self.forward(x)

        log_pz = -0.5 * (z ** 2).sum(dim=1) - 0.5 * self.dim * np.log(2 * np.pi)

        log_px = log_pz + log_det

        return log_px


