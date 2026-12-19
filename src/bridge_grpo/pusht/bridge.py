"""Conditional DSBM and the Gaussian Euler transitions used by TSBM."""

import math
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


def normal(shape, like, rng):
    return torch.randn(shape, device=like.device, dtype=like.dtype, generator=rng)


def mlp(inputs, width, outputs):
    return nn.Sequential(
        nn.Linear(inputs, width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, outputs),
    )


@dataclass
class Path:
    states: torch.Tensor
    shifts: torch.Tensor
    noise: torch.Tensor
    proposal: torch.Tensor

    @property
    def endpoint(self):
        return self.states[:, -1]


class Bridge(nn.Module):
    def __init__(self, horizon, steps, sigma, width=128, features=48):
        super().__init__()
        self.horizon = horizon
        self.dim = 2 * horizon
        self.steps = steps
        self.dt = 1 / steps
        self.sigma = sigma
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(32, 48, 5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(1024, features),
            nn.LayerNorm(features),
            nn.Tanh(),
        )
        self.backward_encoder = deepcopy(self.encoder)
        self.condition_dim = features + 2
        inputs = self.condition_dim + self.dim + 1
        self.forward_drift = mlp(inputs, width, self.dim)
        self.backward_drift = mlp(inputs, width, self.dim)
        self.adapter = mlp(inputs, width, self.dim)
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    def condition(self, pixels, agent, reverse=False):
        encoder = self.backward_encoder if reverse else self.encoder
        return torch.cat((encoder(pixels.permute(0, 3, 1, 2).float() / 255), agent), dim=-1)

    def inputs(self, x, t, condition):
        return torch.cat((x, t.expand(*x.shape[:-1], 1), condition), dim=-1)

    def drift(self, x, t, condition, reverse=False):
        net = self.backward_drift if reverse else self.forward_drift
        return net(self.inputs(x, t, condition)) / (1.08 - t)

    def matching_loss(self, start, end, condition, rng, reverse=False):
        t = torch.rand((len(start), 1), device=start.device, generator=rng)
        x = torch.lerp(start, end, t) + self.sigma * (t * (1 - t)).sqrt() * normal(
            start.shape, start, rng
        )
        return F.mse_loss((1 - t) * self.drift(x, t, condition, reverse), end - x)

    @torch.no_grad()
    def sample(
        self,
        condition,
        rng,
        *,
        start=None,
        reverse=False,
        controlled=True,
        branch_depth=0,
        group_size=1,
        direction=None,
        strength=0.0,
        trace=False,
    ):
        """For branching evaluate the common prefix once per group."""
        batch = len(condition)
        if batch % group_size or not 0 <= branch_depth < self.steps:
            raise ValueError("Invalid group size or branch depth")
        if branch_depth and (start is not None or direction is not None):
            raise ValueError("Branch sampling draws its own shared source and prefix")
        prefix_batch = batch // group_size if branch_depth else batch
        x = normal((prefix_batch, self.dim), condition, rng) if start is None else start
        context = condition[::group_size] if branch_depth else condition
        path, shifts, noises, proposals = [x], [], [], []
        for step in range(self.steps):
            if branch_depth and step == branch_depth:
                x = x.repeat_interleave(group_size, dim=0)
                path = [item.repeat_interleave(group_size, dim=0) for item in path]
                shifts = [item.repeat_interleave(group_size, dim=0) for item in shifts]
                noises = [item.repeat_interleave(group_size, dim=0) for item in noises]
                proposals = [item.repeat_interleave(group_size, dim=0) for item in proposals]
                context = condition
            t = x.new_tensor(step * self.dt)
            shift = (
                math.sqrt(self.dt) * self.adapter(self.inputs(x, t, context))
                if controlled
                else torch.zeros_like(x)
            )
            proposal = torch.zeros_like(x)
            if direction is not None:
                envelope = math.sin(math.pi * (step + 0.5) / self.steps)
                proposal = math.sqrt(self.dt) * strength * envelope * direction
            noise = normal(x.shape, x, rng)
            x = x + self.dt * self.drift(x, t, context, reverse)
            x = x + self.sigma * math.sqrt(self.dt) * (noise + shift + proposal)
            if trace:
                path.append(x)
                shifts.append(shift)
                noises.append(noise)
                proposals.append(proposal)
        if not trace:
            return x
        return Path(*(torch.stack(items, dim=1) for items in (path, shifts, noises, proposals)))

    def adapter_shifts(self, path, condition):
        t = torch.arange(self.steps, device=condition.device)[None, :, None] * self.dt
        context = condition[:, None].expand(-1, self.steps, -1)
        return math.sqrt(self.dt) * self.adapter(self.inputs(path.states[:, :-1], t, context))

    def lean_adjoint(self, path, condition, terminal_gradient):
        """Transpose Jacobian of each frozen base Euler step, applied backwards."""
        gradient = terminal_gradient
        labels = []
        for step in reversed(range(self.steps)):
            labels.append(math.sqrt(self.dt) * self.sigma * gradient)
            with torch.enable_grad():
                x = path.states[:, step].detach().requires_grad_()
                drift = self.drift(x, x.new_tensor(step * self.dt), condition)
                (derivative,) = torch.autograd.grad(drift, x, gradient)
            gradient = gradient + self.dt * derivative
        return torch.stack(list(reversed(labels)), dim=1)


def kl(shift):
    return shift.square().sum(dim=-1) / 2


def log_ratio(delta, old_standard_noise):
    return (delta * old_standard_noise).sum(dim=-1) - kl(delta)
