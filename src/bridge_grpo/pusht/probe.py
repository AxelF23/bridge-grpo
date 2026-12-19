"""Held-out estimate of the reward-tilted action endpoint marginal."""

import torch
from torch.nn import functional as F

from .bridge import normal
from .simulator import encode, play_chunks


@torch.no_grad()
def collect_reference(model, envs, resets, samples, rng):
    """The frozen baseline defines the tilt and spends simulator queries once."""
    conditions, endpoints, coverage, success = [], [], [], []
    device = next(model.parameters()).device
    for reset, _ in resets:
        observations = [env.reset(seed=reset)[0] for env in envs[:samples]]
        context = encode(model, observations[:1], device)
        endpoint = model.sample(context.expand(samples, -1), rng, controlled=False)
        results = play_chunks(model, envs, range(samples), endpoint)
        conditions.append(context[0])
        endpoints.append(endpoint)
        coverage.append([row["coverage"] for row in results])
        success.append([row["success"] for row in results])
    return (
        torch.stack(conditions),
        torch.stack(endpoints),
        torch.tensor(coverage, device=device),
        torch.tensor(success, device=device),
    )


def weighted_sliced_w1(draws, reference, reference_weights, directions):
    """Exact 1D weighted empirical W1 on each fixed projection."""
    left = (draws @ directions.T).transpose(1, 2)
    right = (reference @ directions.T).transpose(1, 2)
    mass = torch.cat(
        (torch.full_like(left, 1 / left.shape[-1]), -reference_weights[:, None].expand_as(right)),
        dim=-1,
    )
    values, order = torch.cat((left, right), dim=-1).sort(dim=-1)
    difference = mass.gather(-1, order).cumsum(dim=-1)[..., :-1]
    return (difference.abs() * values.diff(dim=-1)).sum(dim=-1).mean(dim=1)


@torch.no_grad()
def compare_marginal(model, reference, objective, beta, rng):
    conditions, frozen, coverage, success = reference
    reward = coverage if objective == "coverage" else success.float()
    weights = (reward / beta).softmax(dim=-1)
    count, samples, dimension = frozen.shape
    expanded = conditions.repeat_interleave(samples, dim=0)
    candidate = model.sample(expanded, rng).reshape(count, samples, dimension)
    directions = F.normalize(normal((32, dimension), frozen, rng), dim=-1)
    # Measure distance in the bounded normalized actions actually passed to PushT.
    distance = weighted_sliced_w1(candidate.tanh(), frozen.tanh(), weights, directions)
    return {
        "conditional_sliced_w1_actions": float(distance.mean()),
        "mean_frozen_importance_ess": float(weights.square().sum(dim=-1).reciprocal().mean()),
        "mean_frozen_tilt_reward": float((weights * reward).sum(dim=-1).mean()),
        "mean_frozen_best_of_n_reward": float(reward.amax(dim=-1).mean()),
        "contexts": count,
        "samples_per_context": samples,
    }
