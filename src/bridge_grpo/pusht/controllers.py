"""TSBM corrector matching and shared-architecture controller updates."""

import torch
from torch.nn import functional as F

from .bridge import kl, log_ratio, mlp, normal


def leave_one_out(values):
    count = values.shape[1]
    return (count * values - values.sum(dim=1, keepdim=True)) / (count - 1)


def potential(endpoint, condition, coefficients):
    context = F.pad(condition, (1, 0), value=1)
    linear = context @ coefficients[:, :-1].T
    return (linear * endpoint + 0.5 * coefficients[:, -1] * endpoint.square()).sum(dim=-1)


@torch.no_grad()
def fit_corrector(model, context, initial, endpoint, ridge):
    """Fit a conservative conditional quadratic field to Brownian endpoint scores."""
    features = F.pad(context, (1, 0), value=1).expand(model.dim, -1, -1)
    features = torch.cat((features, endpoint.T.unsqueeze(-1)), dim=-1)
    target = ((initial - endpoint) / model.sigma**2).T.unsqueeze(-1)
    transpose = features.transpose(1, 2)
    identity = torch.eye(features.shape[-1], device=context.device, dtype=context.dtype)
    return torch.linalg.solve(
        transpose @ features / len(context) + ridge * identity,
        transpose @ target / len(context),
    ).squeeze(-1)


@torch.no_grad()
def correctors(model, condition, options, rng):
    context = condition[:: options["group_size"]].repeat_interleave(
        options["corrector_samples"], dim=0
    )
    initial = normal((len(context), model.dim), context, rng)
    # Common noise keeps the correction zero at the frozen starting policy.
    noise_state = rng.get_state()
    old = model.sample(context, rng, start=initial, controlled=False)
    rng.set_state(noise_state)
    current = model.sample(context, rng, start=initial)
    ridge = options["corrector_ridge"]
    first = fit_corrector(model, context, initial, old, ridge)
    second = fit_corrector(model, context, initial, current, ridge)
    return first, second, 2 * len(context) * model.steps


class RewardSurrogate:
    """Differentiable reward fitted to the same true-simulator chunk budget as GRPO."""

    def __init__(self, model):
        device = next(model.parameters()).device
        self.network = mlp(model.condition_dim + model.dim, 128, 1).to(device)
        self.optimizer = torch.optim.AdamW(self.network.parameters(), lr=1e-3)
        self.x = torch.empty((0, model.condition_dim + model.dim), device=device)
        self.y = torch.empty((0,), device=device)

    def inputs(self, condition, endpoint):
        return torch.cat((condition, endpoint.tanh()), dim=-1)

    def predict(self, condition, endpoint):
        return self.network(self.inputs(condition, endpoint)).squeeze(-1).sigmoid()

    def update(self, condition, endpoint, rewards, options, rng, update):
        inputs = self.inputs(condition, endpoint)
        group, groups = options["group_size"], options["groups"]
        holdout_group = (update - 1) % groups
        holdout = torch.arange(len(inputs), device=inputs.device) // group == holdout_group
        limit = options["am_reward_model_history"]
        self.x = torch.cat((self.x, inputs[~holdout]))[-limit:]
        self.y = torch.cat((self.y, rewards[~holdout]))[-limit:]
        for _ in range(options["am_reward_model_steps"]):
            batch = torch.randint(
                len(self.y), (min(len(self.y), 128),), device=inputs.device, generator=rng
            )
            prediction = self.network(self.x[batch]).squeeze(-1).sigmoid()
            loss = F.mse_loss(prediction, self.y[batch])
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
        with torch.no_grad():
            validation = self.predict(condition[holdout], endpoint[holdout])
            return float(F.l1_loss(validation, rewards[holdout]))


def train_controller(
    model,
    optimizer,
    method,
    condition,
    path,
    reward,
    weights,
    failures,
    correction,
    surrogate,
    options,
    rng,
    update,
):
    group = options["group_size"]
    beta = options["beta"]
    with torch.no_grad():
        gain = torch.zeros_like(reward)
        if correction:
            first, second = correction
            gain = beta * (
                potential(path.endpoint, condition, first)
                - potential(path.endpoint, condition, second)
            )
        corrected = reward + gain
        old_kl = kl(path.shifts)
        future = old_kl.flip(1).cumsum(1).flip(1) - old_kl
        returns = corrected[:, None] - beta * future
        grouped = returns.reshape(-1, group, model.steps)
        advantage = leave_one_out(grouped).reshape_as(returns)
        if method == "ppo_tsbm":
            advantage = returns
        elif failures is not None:
            pilot, explore = grouped.chunk(2, dim=1)
            exploratory = explore - pilot.mean(dim=1, keepdim=True)
            if method == "ea_grpo_tsbm":
                rewards = reward.reshape(-1, group)
                best_pilot = rewards[:, : group // 2].amax(dim=1, keepdim=True)
                improvement = (rewards[:, group // 2 :] - best_pilot).clamp_min(0)
                exploratory += (
                    options["exploration_bonus"] * (improvement * failures[:, None])[:, :, None]
                )
            advantage = torch.cat((leave_one_out(pilot), exploratory), dim=1).reshape_as(returns)

    stats = {
        "sample_kl": float(old_kl.sum(dim=1).mean()),
        "mean_abs_corrector_reward": float(gain.abs().mean()),
    }
    if surrogate is not None:
        stats["am_reward_holdout_mae"] = surrogate.update(
            condition, path.endpoint, reward, options, rng, update
        )
        endpoint = path.endpoint.detach().requires_grad_()
        terminal = surrogate.predict(condition, endpoint)
        terminal = terminal + beta * (
            potential(endpoint, condition, first) - potential(endpoint, condition, second)
        )
        (gradient,) = torch.autograd.grad(terminal.sum(), endpoint)
        labels = model.lean_adjoint(path, condition, gradient.detach() / beta)
    if method == "rwr_tsbm":
        # Self-normalized forward-KL projection of the corrected tilt of the frozen law.
        log_weight = corrected / beta + log_ratio(-path.shifts, path.noise).sum(dim=1)
        probability = log_weight.reshape(-1, group).softmax(dim=1)
        stats["mean_importance_ess"] = float(probability.square().sum(dim=1).reciprocal().mean())
        importance = (group * probability).flatten()

    for _ in range(options["optimizer_passes"]):
        shift = model.adapter_shifts(path, condition)
        delta = shift - path.shifts
        if surrogate is not None:
            terms = (shift - labels).square().sum(dim=-1) / 2
        elif method == "rwr_tsbm":
            terms = importance[:, None] * kl(delta - path.noise)
        else:
            ratio = log_ratio(delta, path.noise + path.proposal).clamp(-20, 20).exp()
            clipped = ratio.clamp(1 - options["ratio_clip"], 1 + options["ratio_clip"])
            terms = -torch.minimum(ratio * advantage, clipped * advantage) + beta * kl(shift)
        loss = (terms * weights).sum(dim=1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.adapter.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
    return {**stats, "loss": float(loss.detach()), "gradient_norm": float(norm)}
