# HMAC-SHA256: d09ad3f114d85daec30b8b4c861737b56b92fa7942153099c8aa261b941a693c
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy

class SolidthonLoopLimitExceeded(Exception):
    pass
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:
    import torch
    import torch.nn as nn
    import math

    class FISMF(nn.Module):
        """
        Base class for Fuzzy Inference System Membership Functions.
        Subclasses must implement the forward pass.
        """

        def __init__(self):
            super().__init__()

        def forward(self, x):
            raise NotImplementedError

    class SIGMOID(FISMF):

        def __init__(self, a, c, learnable=False):
            super().__init__()
            if learnable:
                self.a = nn.Parameter(torch.tensor(float(a)))
                self.c = nn.Parameter(torch.tensor(float(c)))
            else:
                self.register_buffer('a', torch.tensor(float(a)))
                self.register_buffer('c', torch.tensor(float(c)))

        def forward(self, x):
            return torch.sigmoid(self.a * (x - self.c))

    class GBELL(FISMF):

        def __init__(self, a, b, c, learnable=False):
            super().__init__()
            if learnable:
                self.a = nn.Parameter(torch.tensor(float(a)))
                self.b = nn.Parameter(torch.tensor(float(b)))
                self.c = nn.Parameter(torch.tensor(float(c)))
            else:
                self.register_buffer('a', torch.tensor(float(a)))
                self.register_buffer('b', torch.tensor(float(b)))
                self.register_buffer('c', torch.tensor(float(c)))

        def forward(self, x):
            eps = 1e-08
            val = torch.abs((x - self.c) / (self.a + eps))
            return 1.0 / (1.0 + torch.pow(val, 2.0 * self.b))

    class GAUSSMF(FISMF):

        def __init__(self, sigma, c, learnable=False):
            super().__init__()
            if learnable:
                self.sigma = nn.Parameter(torch.tensor(float(sigma)))
                self.c = nn.Parameter(torch.tensor(float(c)))
            else:
                self.register_buffer('sigma', torch.tensor(float(sigma)))
                self.register_buffer('c', torch.tensor(float(c)))

        def forward(self, x):
            eps = 1e-08
            return torch.exp(-0.5 * torch.pow((x - self.c) / (self.sigma + eps), 2))

    class TRIMF(FISMF):

        def __init__(self, a, b, c, learnable=False):
            super().__init__()
            if learnable:
                self.a = nn.Parameter(torch.tensor(float(a)))
                self.b = nn.Parameter(torch.tensor(float(b)))
                self.c = nn.Parameter(torch.tensor(float(c)))
            else:
                self.register_buffer('a', torch.tensor(float(a)))
                self.register_buffer('b', torch.tensor(float(b)))
                self.register_buffer('c', torch.tensor(float(c)))

        def forward(self, x):
            eps = 1e-08
            left = (x - self.a) / (self.b - self.a + eps)
            right = (self.c - x) / (self.c - self.b + eps)
            out = torch.minimum(left, right)
            return torch.clamp(out, min=0.0, max=1.0)

    class TRAPMF(FISMF):

        def __init__(self, a, b, c, d, learnable=False):
            super().__init__()
            if learnable:
                self.a = nn.Parameter(torch.tensor(float(a)))
                self.b = nn.Parameter(torch.tensor(float(b)))
                self.c = nn.Parameter(torch.tensor(float(c)))
                self.d = nn.Parameter(torch.tensor(float(d)))
            else:
                self.register_buffer('a', torch.tensor(float(a)))
                self.register_buffer('b', torch.tensor(float(b)))
                self.register_buffer('c', torch.tensor(float(c)))
                self.register_buffer('d', torch.tensor(float(d)))

        def forward(self, x):
            eps = 1e-08
            left = (x - self.a) / (self.b - self.a + eps)
            right = (self.d - x) / (self.d - self.c + eps)
            out = torch.minimum(torch.minimum(left, torch.ones_like(x)), right)
            return torch.clamp(out, min=0.0, max=1.0)

    class NEURAL_NET(FISMF):
        """
        A small neural network to learn arbitrary membership functions.
        Ensures output is in [0, 1] using sigmoid on the final layer.
        """

        def __init__(self, hidden_dim=8, learnable=True):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(1, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1), nn.Sigmoid())

        def forward(self, x):
            orig_shape = x.shape
            x_flat = x.view(-1, 1)
            out = self.net(x_flat)
            return out.view(orig_shape)
finally:
    system.watchdog.stop()
    system.exit_sandbox()