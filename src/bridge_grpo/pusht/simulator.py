"""Stock PushT simulation, fixed warm-up contexts, and held-out rollouts."""

import numpy as np
import torch

from .bridge import Path, normal


def environments(config, count, limit):
    import gym_pusht  # noqa: F401
    import gymnasium as gym

    size = config["dataset"]["image_size"]
    return [
        gym.make(
            config["environment"],
            obs_type="pixels_agent_pos",
            render_mode="rgb_array",
            observation_width=size,
            observation_height=size,
            max_episode_steps=limit,
        )
        for _ in range(count)
    ]


def encode(model, observations, device):
    pixels = torch.as_tensor(np.stack([obs["pixels"] for obs in observations]), device=device)
    agent = (
        torch.as_tensor(
            np.stack([obs["agent_pos"] for obs in observations]), dtype=torch.float32, device=device
        )
        / 256
        - 1
    )
    return model.condition(pixels, agent)


def commands(endpoint, horizon):
    return ((endpoint.tanh() + 1) * 256).reshape(-1, horizon, 2).detach().cpu().numpy()


def execute(env, actions):
    """Advance one chunk up to the stock termination or time limit."""
    peak = 0.0
    for steps, action in enumerate(actions, 1):
        obs, reward, terminated, truncated, info = env.step(action)
        peak = max(peak, float(reward))
        if terminated or truncated:
            break
    return obs, info, steps, terminated or truncated, peak


@torch.no_grad()
def contexts(model, envs, reset_seeds, group, options, rng):
    """Choose one deterministic frozen-policy warm-up prefix per physical reset."""
    prefix_steps = 0
    observations, starting_coverages = [], []
    for index, seed in enumerate(reset_seeds):
        copies = envs[index * group : (index + 1) * group]
        initial = [env.reset(seed=int(seed))[0] for env in copies]
        live = initial
        representative = copies[0]
        for _ in range(int(seed) % (1 + options["warmup_chunks"])):
            condition = encode(model, [live[0]], next(model.parameters()).device)
            endpoint = model.sample(condition, rng, controlled=False)
            action = commands(endpoint, model.horizon)[0]
            progressed = [execute(env, action) for env in copies]
            prefix_steps += sum(item[2] for item in progressed)
            if progressed[0][3]:
                live = [env.reset(seed=int(seed))[0] for env in copies]
                break
            live = [item[0] for item in progressed]
        observations += live
        starting_coverages.append(float(representative.unwrapped._get_coverage()))
    condition = encode(model, observations[::group], next(model.parameters()).device)
    return condition.repeat_interleave(group, dim=0), starting_coverages, prefix_steps


def sample_branch_groups(model, condition, rng, group):
    group_count = len(condition) // group
    order = torch.randperm(group_count, generator=rng, device=condition.device)
    branches = order[: group_count // 2]
    independent = order[group_count // 2 :]
    paths, indices = [], []
    weights = condition.new_ones((len(condition), model.steps))
    depth = model.steps // 2
    offsets = torch.arange(group, device=condition.device)
    for selected, prefix in ((branches, depth), (independent, 0)):
        rows = (selected[:, None] * group + offsets).flatten()
        paths.append(
            model.sample(condition[rows], rng, trace=True, branch_depth=prefix, group_size=group)
        )
        indices.append(rows)
        weights[rows, :depth] = 0 if prefix else group_count / len(independent)
    restore = torch.cat(indices).argsort()
    batch = Path(
        *(
            torch.cat([getattr(path, name) for path in paths])[restore]
            for name in ("states", "shifts", "noise", "proposal")
        )
    )
    steps = len(condition) * model.steps - len(branches) * (group - 1) * depth
    return batch, weights, steps


def sample_ea_groups(model, condition, envs, start, config, reward_mode, rng, boosted):
    group = config["group_size"]
    groups = len(condition) // group
    is_pilot = torch.arange(group, device=condition.device).expand(groups, -1) < group // 2
    pilot_rows = is_pilot.flatten().nonzero().flatten()
    explore_rows = (~is_pilot).flatten().nonzero().flatten()
    pilots = model.sample(condition[pilot_rows], rng, trace=True)
    pilot_results = play_chunks(model, envs, pilot_rows.tolist(), pilots.endpoint)
    if reward_mode == "success":
        failures = ~np.array([ep["success"] for ep in pilot_results]).reshape(groups, -1).any(1)
    else:
        gained = np.array([ep["coverage"] for ep in pilot_results]).reshape(groups, -1)
        failures = ~(gained > np.asarray(start)[:, None] + config["exploration_coverage_gain"]).any(
            1
        )
    failure = torch.as_tensor(failures, device=condition.device)
    direction = normal((len(explore_rows), model.dim), condition, rng)
    direction = torch.nn.functional.normalize(direction, dim=-1)
    direction *= failure.repeat_interleave(group // 2)[:, None]
    explored = model.sample(
        condition[explore_rows],
        rng,
        trace=True,
        direction=direction,
        strength=config["exploration_strength"] if boosted else 0.0,
    )
    explore_results = play_chunks(model, envs, explore_rows.tolist(), explored.endpoint)
    restore = torch.cat((pilot_rows, explore_rows)).argsort()
    paths = Path(
        *(
            torch.cat([getattr(pilots, name), getattr(explored, name)])[restore]
            for name in ("states", "shifts", "noise", "proposal")
        )
    )
    results = [dict(ep) for ep in pilot_results + explore_results]
    return paths, [results[i] for i in restore.tolist()], failure


def play_chunks(model, envs, rows, endpoints):
    metrics = []
    for i, action in zip(rows, commands(endpoints, model.horizon), strict=True):
        _, info, steps, _, peak = execute(envs[i], action)
        metrics.append(
            {
                "coverage": float(info["coverage"]),
                "success": bool(info["is_success"]),
                "steps": steps,
                "peak_reward": peak,
            }
        )
    return metrics


def test_resets(env, options, per_stratum):
    labels = ("near", "middle", "far")
    buckets = {label: [] for label in labels}
    thresholds = options["initial_distance_thresholds_px"]
    for seed in range(options["seed"], options["seed"] + 10_000):
        _, info = env.reset(seed=seed)
        distance = np.linalg.norm(info["block_pose"][:2] - info["goal_pose"][:2])
        label = labels[np.searchsorted(thresholds, distance, side="right")]
        if len(buckets[label]) < per_stratum:
            buckets[label].append((seed, label))
        if all(len(values) == per_stratum for values in buckets.values()):
            return [item for triplet in zip(*buckets.values(), strict=True) for item in triplet]
    raise ValueError(f"Unable to fill all evaluation strata: {buckets}")


@torch.no_grad()
def evaluate(model, envs, resets, seed):
    results = []
    for offset in range(0, len(resets), len(envs)):
        batch = resets[offset : offset + len(envs)]
        active_envs = envs[: len(batch)]
        rng = torch.Generator(device=next(model.parameters()).device).manual_seed(seed + offset)
        observations = [env.reset(seed=reset)[0] for env, (reset, _) in zip(active_envs, batch)]
        rows = [
            {"reset": reset, "stratum": label, "steps": 0, "max_reward": 0.0}
            for reset, label in batch
        ]
        active = list(range(len(batch)))
        while active:
            condition = encode(model, observations, next(model.parameters()).device)
            actions = commands(model.sample(condition, rng), model.horizon)
            continuing = []
            for index in active:
                obs, info, steps, done, peak = execute(active_envs[index], actions[index])
                observations[index] = obs
                row = rows[index]
                row["steps"] += steps
                row["max_reward"] = max(row["max_reward"], peak)
                if done:
                    row["success"] = bool(info["is_success"])
                    row["final_coverage"] = float(info["coverage"])
                else:
                    continuing.append(index)
            active = continuing
        results.extend(rows)
    return results


def evaluation_metrics(rows):
    def metrics(subset):
        hits = [row["steps"] for row in subset if row["success"]]
        return {
            "episodes": len(subset),
            "success_rate": len(hits) / len(subset),
            "mean_final_coverage": float(np.mean([row["final_coverage"] for row in subset])),
            "mean_max_reward": float(np.mean([row["max_reward"] for row in subset])),
            "mean_steps_to_success": float(np.mean(hits)) if hits else None,
        }

    return {
        **metrics(rows),
        "strata": {
            label: metrics([row for row in rows if row["stratum"] == label])
            for label in ("near", "middle", "far")
        },
    }
