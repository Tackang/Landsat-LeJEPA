"""SIGReg (Sketched Isotropic Gaussian Regularization, Balestriero and LeCun 2025): sketched Epps-Pulley statistic.

proj [T, B, D]: T independent distributions (sequence positions or map pixels), each with B samples. Every call draws
1,024 random unit directions (seeded by the training step so all ranks use the same directions), evaluates the
empirical characteristic function on 17 points of [0, 3] against the standard Gaussian with trapezoid weights times
the Gaussian window exp(-t^2 / 2), and averages the statistic over directions and the T distributions. With
sync=True the characteristic-function means are all-reduced across ranks, so the statistic is that of the global
batch (n = B x world).
Adapted from LeWorldModel (https://github.com/lucas-maes/le-wm, MIT License, Copyright (c) 2026 Lucas Maes); the
step-seeded directions and the cross-rank reduction are additions.
"""
import torch


class SIGReg(torch.nn.Module):
    def __init__(self, knots=17, num_proj=1024):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj, step=None, sync=False):
        if step is not None:
            g = torch.Generator(device="cpu"); g.manual_seed(int(step))
            A = torch.randn(proj.size(-1), self.num_proj, generator=g).to(proj.device)
        else:
            A = torch.randn(proj.size(-1), self.num_proj, device=proj.device)
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t
        cm = x_t.cos().mean(-3)
        sm = x_t.sin().mean(-3)
        n = proj.size(-2)
        if sync and torch.distributed.is_available() and torch.distributed.is_initialized():
            from torch.distributed.nn.functional import all_reduce
            w = torch.distributed.get_world_size()
            cm = all_reduce(cm.float()) / w
            sm = all_reduce(sm.float()) / w
            n = n * w
        err = (cm - self.phi).square() + sm.square()
        return ((err @ self.weights) * n).mean()
