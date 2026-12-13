#!/usr/bin/env python3
"""Train/audit gate for a short-block behavior-policy certificate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from scripts.run_robust_bpo_frozenlake import epsilon_greedy_target, model_arrays
from src.robust_bpo import (
    direct_block_variance_audit,
    interpolated_behavior_family,
    tabular_pdis_moments,
    variance_optimal_behavior,
)


def simulate_from_start(policy, transition, reward, episodes, rng, start_state):
    """Draw independent fixed-horizon trajectories from one start state."""

    horizon, _, action_count = policy.shape
    states = np.zeros((episodes, horizon + 1), dtype=int)
    states[:, 0] = start_state
    actions = np.zeros((episodes, horizon), dtype=int)
    rewards = np.zeros((episodes, horizon), dtype=float)
    for stage in range(horizon):
        for episode in range(episodes):
            state = states[episode, stage]
            action = rng.choice(action_count, p=policy[stage, state])
            next_state = rng.choice(
                transition.shape[-1], p=transition[stage, state, action]
            )
            actions[episode, stage] = action
            rewards[episode, stage] = reward[stage, state, action, next_state]
            states[episode, stage + 1] = next_state
    return states, actions, rewards


def learn_one_step_design(states, actions, rewards, target, gamma, start_state):
    """Freeze a bootstrap and proposal using training trajectories only."""

    episode_count, horizon = actions.shape
    state_count = target.shape[1]
    future_return = np.zeros(episode_count, dtype=float)
    for stage in range(1, horizon):
        future_return += gamma ** (stage - 1) * rewards[:, stage]

    bootstrap = np.zeros(state_count, dtype=float)
    state_counts = np.zeros(state_count, dtype=int)
    np.add.at(bootstrap, states[:, 1], future_return)
    np.add.at(state_counts, states[:, 1], 1)
    bootstrap = np.divide(
        bootstrap,
        state_counts,
        out=np.zeros_like(bootstrap),
        where=state_counts > 0,
    )

    squared_target = (rewards[:, 0] + gamma * bootstrap[states[:, 1]]) ** 2
    action_count = target.shape[2]
    moment = np.zeros(action_count, dtype=float)
    action_counts = np.zeros(action_count, dtype=int)
    np.add.at(moment, actions[:, 0], squared_target)
    np.add.at(action_counts, actions[:, 0], 1)
    fallback = float(np.mean(squared_target)) if episode_count else 1.0
    moment = np.divide(
        moment,
        action_counts,
        out=np.full_like(moment, fallback),
        where=action_counts > 0,
    )

    target_block = target[:1].copy()
    proposal = target_block.copy()
    proposal[0, start_state] = variance_optimal_behavior(
        target_block[0, start_state], moment, probability_floor=1e-6
    )
    return bootstrap, proposal, moment, state_counts, action_counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/robust_bpo_block_cliffwalking.json"
    )
    parser.add_argument(
        "--output", default="results/robust_bpo_block_cliffwalking.json"
    )
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    if config["block_length"] != 1:
        raise ValueError("this public gate currently implements block_length=1")

    env = gym.make(config["environment"])
    transition, reward = model_arrays(env, config["horizon"])
    stationary = epsilon_greedy_target(
        transition, reward, config["gamma"], config["epsilon"]
    )
    target = np.tile(stationary, (config["horizon"], 1, 1))
    target_block = target[:1]
    start_state = 36
    rng = np.random.default_rng(config["seed"])
    records = []
    maximum_audit = max(config["audit_sizes"])

    for replicate in range(config["replicates"]):
        train_states, train_actions, train_rewards = simulate_from_start(
            target,
            transition,
            reward,
            config["training_episodes"],
            rng,
            start_state,
        )
        bootstrap, proposal, moment, state_counts, action_counts = learn_one_step_design(
            train_states,
            train_actions,
            train_rewards,
            target,
            config["gamma"],
            start_state,
        )
        family = interpolated_behavior_family(
            target_block, proposal, config["candidate_interpolations"]
        )
        audit_states, audit_actions, audit_rewards = simulate_from_start(
            target_block,
            transition[:1],
            reward[:1],
            maximum_audit,
            rng,
            start_state,
        )

        baseline_recursion = tabular_pdis_moments(
            target_block,
            target_block,
            transition[:1],
            reward[:1],
            gamma=config["gamma"],
            terminal_value=bootstrap,
        )
        baseline = baseline_recursion.second_moment[0, start_state]
        target_mean = baseline_recursion.value[0, start_state]
        baseline_variance = baseline - target_mean**2
        oracle_moment = np.sum(
            transition[0, start_state]
            * (
                reward[0, start_state]
                + config["gamma"] * bootstrap[None, :]
            )
            ** 2,
            axis=-1,
        )
        oracle_behavior = variance_optimal_behavior(
            target_block[0, start_state], oracle_moment, probability_floor=1e-6
        )
        oracle_policy = target_block.copy()
        oracle_policy[0, start_state] = oracle_behavior
        oracle_second = tabular_pdis_moments(
            target_block,
            oracle_policy,
            transition[:1],
            reward[:1],
            gamma=config["gamma"],
            terminal_value=bootstrap,
        ).second_moment[0, start_state]
        candidate_second_moments = np.asarray(
            [
                tabular_pdis_moments(
                    target_block,
                    behavior,
                    transition[:1],
                    reward[:1],
                    gamma=config["gamma"],
                    terminal_value=bootstrap,
                ).second_moment[0, start_state]
                for behavior in family
            ]
        )
        true_differences = candidate_second_moments - baseline

        replicate_rows = []
        for audit_size in config["audit_sizes"]:
            audit = direct_block_variance_audit(
                audit_states[:audit_size],
                audit_actions[:audit_size],
                audit_rewards[:audit_size],
                target_block,
                family,
                bootstrap,
                audit_policy=target_block,
                reward_bound=100.0,
                bootstrap_bound=float(np.max(np.abs(bootstrap))),
                gamma=config["gamma"],
                delta=config["delta"],
                interval_method="empirical_bernstein",
            )
            selected_second = candidate_second_moments[audit.selected_index]
            empirical_selected_index = int(np.argmin(audit.empirical_differences))
            empirical_selected_second = candidate_second_moments[
                empirical_selected_index
            ]
            covered = bool(
                np.all(audit.lower <= true_differences + 1e-10)
                and np.all(true_differences <= audit.upper + 1e-10)
            )
            row = {
                    "replicate": replicate,
                    "audit_size": audit_size,
                    "covered": covered,
                    "strictly_certified": audit.strictly_certified,
                    "selected_index": audit.selected_index,
                    "selected_interpolation": config["candidate_interpolations"][
                        audit.selected_index
                    ],
                    "selected_ratio": float(selected_second / baseline),
                    "selected_variance_ratio": float(
                        (selected_second - target_mean**2) / baseline_variance
                    ),
                    "plugin_variance_ratio": float(
                        (candidate_second_moments[-1] - target_mean**2)
                        / baseline_variance
                    ),
                    "oracle_variance_ratio": float(
                        (oracle_second - target_mean**2) / baseline_variance
                    ),
                    "empirical_selected_index": empirical_selected_index,
                    "empirical_selected_interpolation": config[
                        "candidate_interpolations"
                    ][empirical_selected_index],
                    "empirical_selected_variance_ratio": float(
                        (empirical_selected_second - target_mean**2)
                        / baseline_variance
                    ),
                    "covered_violation": bool(
                        covered and selected_second > baseline + 1e-10
                    ),
                    "baseline_second_moment": float(baseline),
                    "selected_second_moment": float(selected_second),
                    "bootstrap_bound": float(np.max(np.abs(bootstrap))),
                    "proposal_at_start": proposal[0, start_state].tolist(),
                    "estimated_moment_at_start": moment.tolist(),
                    "training_action_counts": action_counts.tolist(),
                    "reachable_bootstrap_states": int(np.sum(state_counts > 0)),
                    "true_differences": true_differences.tolist(),
                    "audit_lower": audit.lower.tolist(),
                    "audit_upper": audit.upper.tolist(),
                }
            records.append(row)
            replicate_rows.append(row)

        final_row = next(
            row for row in replicate_rows if row["audit_size"] == maximum_audit
        )
        selected_behavior = family[final_row["selected_index"]]
        deployment = simulate_from_start(
            selected_behavior,
            transition[:1],
            reward[:1],
            config["deployment_samples"],
            rng,
            start_state,
        )
        on_policy_deployment = simulate_from_start(
            target_block,
            transition[:1],
            reward[:1],
            config["deployment_samples"],
            rng,
            start_state,
        )
        deploy_states, deploy_actions, deploy_rewards = deployment
        on_states, _, on_rewards = on_policy_deployment
        rows = np.arange(config["deployment_samples"])
        selected_probability = selected_behavior[
            0, deploy_states[:, 0], deploy_actions[:, 0]
        ]
        target_probability = target_block[
            0, deploy_states[:, 0], deploy_actions[:, 0]
        ]
        weights = target_probability / selected_probability
        selected_targets = weights * (
            deploy_rewards[:, 0] + config["gamma"] * bootstrap[deploy_states[:, 1]]
        )
        on_targets = (
            on_rewards[:, 0] + config["gamma"] * bootstrap[on_states[:, 1]]
        )
        true_mean = target_mean
        batch = config["mse_batch_size"]
        if config["deployment_samples"] % batch:
            raise ValueError("deployment_samples must be divisible by mse_batch_size")
        selected_batch_means = selected_targets.reshape(-1, batch).mean(axis=1)
        on_batch_means = on_targets.reshape(-1, batch).mean(axis=1)
        final_row.update(
            {
                "deployment_true_mean": float(true_mean),
                "deployment_selected_bias": float(selected_targets.mean() - true_mean),
                "deployment_on_policy_bias": float(on_targets.mean() - true_mean),
                "deployment_empirical_variance_ratio": float(
                    np.var(selected_targets, ddof=1) / np.var(on_targets, ddof=1)
                ),
                "deployment_empirical_mse_ratio": float(
                    np.mean((selected_batch_means - true_mean) ** 2)
                    / np.mean((on_batch_means - true_mean) ** 2)
                ),
                "deployment_ess_fraction": float(
                    weights.sum() ** 2
                    / (len(weights) * np.sum(weights**2))
                ),
            }
        )

    summary = {}
    for audit_size in config["audit_sizes"]:
        rows = [row for row in records if row["audit_size"] == audit_size]
        summary[str(audit_size)] = {
            "coverage": float(np.mean([row["covered"] for row in rows])),
            "strict_rate": float(
                np.mean([row["strictly_certified"] for row in rows])
            ),
            "mean_selected_ratio": float(
                np.mean([row["selected_ratio"] for row in rows])
            ),
            "median_selected_ratio": float(
                np.median([row["selected_ratio"] for row in rows])
            ),
            "mean_selected_variance_ratio": float(
                np.mean([row["selected_variance_ratio"] for row in rows])
            ),
            "mean_plugin_variance_ratio": float(
                np.mean([row["plugin_variance_ratio"] for row in rows])
            ),
            "mean_oracle_variance_ratio": float(
                np.mean([row["oracle_variance_ratio"] for row in rows])
            ),
            "mean_empirical_selected_variance_ratio": float(
                np.mean([row["empirical_selected_variance_ratio"] for row in rows])
            ),
            "mean_selected_interpolation": float(
                np.mean([row["selected_interpolation"] for row in rows])
            ),
            "covered_violation_rate": float(
                np.mean([row["covered_violation"] for row in rows])
            ),
        }
    output = {
        "config": config,
        "environment": config["environment"],
        "start_state": start_state,
        "design_information": "training trajectories only",
        "selection_information": "independent audit trajectories only",
        "model_usage": "exact evaluation only; excluded from design and selection",
        "estimand": "variance of the one-step importance-weighted FQE target with a frozen learned bootstrap",
        "summary": summary,
        "records": records,
    }
    final_rows = [row for row in records if row["audit_size"] == maximum_audit]
    output["deployment_summary"] = {
        "audit_size_used_for_selection": maximum_audit,
        "deployment_samples_per_replicate": config["deployment_samples"],
        "mse_batch_size": config["mse_batch_size"],
        "mean_absolute_selected_bias": float(
            np.mean([abs(row["deployment_selected_bias"]) for row in final_rows])
        ),
        "mean_absolute_on_policy_bias": float(
            np.mean([abs(row["deployment_on_policy_bias"]) for row in final_rows])
        ),
        "mean_empirical_variance_ratio": float(
            np.mean([row["deployment_empirical_variance_ratio"] for row in final_rows])
        ),
        "mean_empirical_mse_ratio": float(
            np.mean([row["deployment_empirical_mse_ratio"] for row in final_rows])
        ),
        "mean_ess_fraction": float(
            np.mean([row["deployment_ess_fraction"] for row in final_rows])
        ),
    }
    Path(args.output).write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
