#!/usr/bin/env python3
"""Stochastic first-decision Blackjack gate for the block certificate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from src.robust_bpo import (
    direct_contextual_block1_audit,
    ratio_banded_behavior_family,
    variance_optimal_behavior,
)


def state_space():
    return [
        (player, dealer, bool(ace))
        for player in range(4, 32)
        for dealer in range(1, 11)
        for ace in (0, 1)
    ]


def target_probabilities(state, epsilon, stick_threshold):
    greedy = 1 if state[0] < stick_threshold else 0
    probabilities = np.full(2, epsilon / 2.0, dtype=float)
    probabilities[greedy] += 1.0 - epsilon
    return probabilities


def training_episodes(config, count, seed, rng):
    """Return first transitions and target-policy returns after that step."""

    env = gym.make(
        config["environment"], natural=config["natural"], sab=config["sab"]
    )
    rows = []
    future_returns = np.zeros(count, dtype=float)
    for episode in range(count):
        state, _ = env.reset(seed=seed if episode == 0 else None)
        probabilities = target_probabilities(
            state, config["epsilon"], config["stick_threshold"]
        )
        action = int(rng.choice(2, p=probabilities))
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        stored_next = None if done else next_state
        future = 0.0
        discount = 1.0
        while not done:
            probabilities_next = target_probabilities(
                next_state, config["epsilon"], config["stick_threshold"]
            )
            action_next = int(rng.choice(2, p=probabilities_next))
            next_state, later_reward, terminated, truncated, _ = env.step(action_next)
            future += discount * float(later_reward)
            discount *= config["gamma"]
            done = terminated or truncated
        rows.append((state, action, float(reward), stored_next))
        future_returns[episode] = future
    env.close()
    return rows, future_returns


def first_blocks(config, count, seed, rng, behavior, index, bootstrap):
    """Draw iid first-decision blocks and their importance-weighted targets."""

    env = gym.make(
        config["environment"], natural=config["natural"], sab=config["sab"]
    )
    state_indices = np.zeros(count, dtype=int)
    actions = np.zeros(count, dtype=int)
    targets = np.zeros(count, dtype=float)
    target_actions = np.zeros(count, dtype=float)
    behavior_actions = np.zeros(count, dtype=float)
    for sample in range(count):
        state, _ = env.reset(seed=seed if sample == 0 else None)
        state_index = index[state]
        action = int(rng.choice(2, p=behavior[state_index]))
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        target_row = target_probabilities(
            state, config["epsilon"], config["stick_threshold"]
        )
        state_indices[sample] = state_index
        actions[sample] = action
        targets[sample] = float(reward) + (
            0.0 if done else config["gamma"] * bootstrap.get(next_state, 0.0)
        )
        target_actions[sample] = target_row[action]
        behavior_actions[sample] = behavior[state_index, action]
    env.close()
    estimates = target_actions / behavior_actions * targets
    return state_indices, actions, targets, estimates


def learn_design(config, rows, future_returns, states, target):
    bootstrap_sum = {}
    bootstrap_count = {}
    for (_, _, _, next_state), future in zip(rows, future_returns):
        if next_state is not None:
            bootstrap_sum[next_state] = bootstrap_sum.get(next_state, 0.0) + future
            bootstrap_count[next_state] = bootstrap_count.get(next_state, 0) + 1
    bootstrap = {
        state: float(np.clip(bootstrap_sum[state] / bootstrap_count[state], -1.0, 1.0))
        for state in bootstrap_sum
    }

    moment_sum = {}
    moment_count = {}
    for state, action, reward, next_state in rows:
        target_value = reward + (
            0.0
            if next_state is None
            else config["gamma"] * bootstrap.get(next_state, 0.0)
        )
        key = (state, action)
        moment_sum[key] = moment_sum.get(key, 0.0) + target_value**2
        moment_count[key] = moment_count.get(key, 0) + 1

    proposal = np.zeros_like(target)
    for state_index, state in enumerate(states):
        moment = np.asarray(
            [
                moment_sum.get((state, action), 0.0) / moment_count[(state, action)]
                if moment_count.get((state, action), 0)
                else 1.0
                for action in range(2)
            ]
        )
        proposal[state_index] = variance_optimal_behavior(
            target[state_index], moment, probability_floor=1e-6
        )
    return bootstrap, proposal, bootstrap_count, moment_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/robust_bpo_block_blackjack.json"
    )
    parser.add_argument(
        "--output", default="results/robust_bpo_block_blackjack.json"
    )
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    states = state_space()
    index = {state: state_index for state_index, state in enumerate(states)}
    target = np.stack(
        [
            target_probabilities(
                state, config["epsilon"], config["stick_threshold"]
            )
            for state in states
        ]
    )
    maximum_audit = max(config["audit_sizes"])
    records = []
    rng = np.random.default_rng(config["seed"])

    for replicate in range(config["replicates"]):
        rows, future_returns = training_episodes(
            config,
            config["training_episodes"],
            config["seed"] + 1000 * replicate,
            rng,
        )
        bootstrap, proposal, bootstrap_count, moment_count = learn_design(
            config, rows, future_returns, states, target
        )
        family, ratio_lower, ratio_upper = ratio_banded_behavior_family(
            target,
            proposal,
            config["candidate_interpolations"],
            ratio_cap=config["ratio_cap"],
        )
        audit_states, audit_actions, audit_targets, _ = first_blocks(
            config,
            maximum_audit,
            config["seed"] + 1000 * replicate + 1,
            rng,
            target,
            index,
            bootstrap,
        )
        audit_target_action = target[audit_states, audit_actions]
        audit_candidate_action = family[:, audit_states, audit_actions]

        replicate_rows = []
        for audit_size in config["audit_sizes"]:
            audit = direct_contextual_block1_audit(
                audit_target_action[:audit_size],
                audit_candidate_action[:, :audit_size],
                audit_targets[:audit_size],
                ratio_lower,
                ratio_upper,
                target_bound=2.0,
                delta=config["delta"],
            )
            row = {
                "replicate": replicate,
                "audit_size": audit_size,
                "selected_index": audit.selected_index,
                "selected_interpolation": config["candidate_interpolations"][
                    audit.selected_index
                ],
                "strictly_certified": audit.strictly_certified,
                "empirical_differences": audit.empirical_differences.tolist(),
                "lower": audit.lower.tolist(),
                "upper": audit.upper.tolist(),
            }
            records.append(row)
            replicate_rows.append(row)

        evaluation_states, evaluation_actions, evaluation_targets, _ = first_blocks(
            config,
            config["evaluation_samples"],
            config["seed"] + 1000 * replicate + 2,
            rng,
            target,
            index,
            bootstrap,
        )
        evaluation_target_action = target[evaluation_states, evaluation_actions]
        candidate_seconds = np.asarray(
            [
                np.mean(
                    evaluation_target_action
                    / family[candidate, evaluation_states, evaluation_actions]
                    * evaluation_targets**2
                )
                for candidate in range(len(family))
            ]
        )
        target_mean = float(np.mean(evaluation_targets))
        baseline_second = float(candidate_seconds[0])
        baseline_variance = baseline_second - target_mean**2
        true_variance_ratios = (candidate_seconds - target_mean**2) / baseline_variance
        for row in replicate_rows:
            row["evaluation_variance_ratio"] = float(
                true_variance_ratios[row["selected_index"]]
            )
            row["plugin_evaluation_variance_ratio"] = float(true_variance_ratios[-1])

        final_row = replicate_rows[-1]
        selected_behavior = family[final_row["selected_index"]]
        _, _, _, selected_estimates = first_blocks(
            config,
            config["deployment_samples"],
            config["seed"] + 1000 * replicate + 3,
            rng,
            selected_behavior,
            index,
            bootstrap,
        )
        _, _, _, on_policy_estimates = first_blocks(
            config,
            config["deployment_samples"],
            config["seed"] + 1000 * replicate + 4,
            rng,
            target,
            index,
            bootstrap,
        )
        batch = config["mse_batch_size"]
        selected_means = selected_estimates.reshape(-1, batch).mean(axis=1)
        on_policy_means = on_policy_estimates.reshape(-1, batch).mean(axis=1)
        final_row.update(
            {
                "deployment_variance_ratio": float(
                    np.var(selected_estimates, ddof=1)
                    / np.var(on_policy_estimates, ddof=1)
                ),
                "deployment_mse_ratio": float(
                    np.mean((selected_means - target_mean) ** 2)
                    / np.mean((on_policy_means - target_mean) ** 2)
                ),
                "deployment_selected_bias": float(
                    np.mean(selected_estimates) - target_mean
                ),
                "deployment_on_policy_bias": float(
                    np.mean(on_policy_estimates) - target_mean
                ),
                "reachable_bootstrap_states": len(bootstrap_count),
                "observed_training_state_actions": len(moment_count),
            }
        )

    summary = {}
    for audit_size in config["audit_sizes"]:
        selected_rows = [row for row in records if row["audit_size"] == audit_size]
        summary[str(audit_size)] = {
            "strict_rate": float(
                np.mean([row["strictly_certified"] for row in selected_rows])
            ),
            "mean_selected_interpolation": float(
                np.mean([row["selected_interpolation"] for row in selected_rows])
            ),
            "mean_evaluation_variance_ratio": float(
                np.mean([row["evaluation_variance_ratio"] for row in selected_rows])
            ),
            "evaluation_variance_ratio_sd": float(
                np.std(
                    [row["evaluation_variance_ratio"] for row in selected_rows],
                    ddof=1,
                )
            ),
            "mean_plugin_evaluation_variance_ratio": float(
                np.mean(
                    [row["plugin_evaluation_variance_ratio"] for row in selected_rows]
                )
            ),
        }
    final_rows = [row for row in records if row["audit_size"] == maximum_audit]
    deployment_summary = {
        "mean_variance_ratio": float(
            np.mean([row["deployment_variance_ratio"] for row in final_rows])
        ),
        "variance_ratio_sd": float(
            np.std([row["deployment_variance_ratio"] for row in final_rows], ddof=1)
        ),
        "mean_mse_ratio": float(
            np.mean([row["deployment_mse_ratio"] for row in final_rows])
        ),
        "mse_ratio_sd": float(
            np.std([row["deployment_mse_ratio"] for row in final_rows], ddof=1)
        ),
        "mean_absolute_selected_bias": float(
            np.mean([abs(row["deployment_selected_bias"]) for row in final_rows])
        ),
        "mean_absolute_on_policy_bias": float(
            np.mean([abs(row["deployment_on_policy_bias"]) for row in final_rows])
        ),
    }
    output = {
        "config": config,
        "environment": config["environment"],
        "state_law": "iid initial Blackjack states before the first decision",
        "design_information": "target-policy training episodes only",
        "selection_information": "independent target-policy first-decision blocks only",
        "evaluation_information": "independent target-law evaluation and direct candidate deployment",
        "estimand": "variance of a one-step importance-weighted target with a frozen Monte Carlo bootstrap",
        "summary": summary,
        "deployment_summary": deployment_summary,
        "records": records,
    }
    Path(args.output).write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"summary": summary, "deployment": deployment_summary}, indent=2))


if __name__ == "__main__":
    main()
