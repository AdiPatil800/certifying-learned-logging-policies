#!/usr/bin/env python3
"""Public FrozenLake gate for stagewise confidence-safe behavior design."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from src.robust_bpo import (
    direct_pdis_variance_audit,
    exact_backward_certified_behavior,
    interpolated_behavior_family,
    stagewise_certified_behavior_from_pilot,
    stagewise_plugin_behavior_from_pilot,
    tabular_pdis_moments,
)


def model_arrays(env, horizon):
    state_count = env.observation_space.n
    action_count = env.action_space.n
    transition = np.zeros((horizon, state_count, action_count, state_count))
    reward_numerator = np.zeros_like(transition)
    for state in range(state_count):
        for action in range(action_count):
            for probability, next_state, reward, _ in env.unwrapped.P[state][action]:
                transition[:, state, action, next_state] += probability
                reward_numerator[:, state, action, next_state] += probability * reward
    reward = np.divide(
        reward_numerator,
        transition,
        out=np.zeros_like(reward_numerator),
        where=transition > 0,
    )
    return transition, reward


def epsilon_greedy_target(transition, reward, gamma, epsilon):
    _, state_count, action_count, _ = transition.shape
    value = np.zeros(state_count)
    for _ in range(10000):
        q_value = np.sum(
            transition[0] * (reward[0] + gamma * value[None, None, :]), axis=-1
        )
        updated = np.max(q_value, axis=-1)
        if np.max(np.abs(updated - value)) < 1e-13:
            break
        value = updated
    policy = np.full((state_count, action_count), epsilon / action_count)
    best = np.argmax(q_value, axis=-1)
    policy[np.arange(state_count), best] += 1.0 - epsilon
    tied = np.ptp(q_value, axis=-1) < 1e-12
    policy[tied] = 1.0 / action_count
    return policy


def simulate(policy, transition, reward, episodes, rng):
    horizon, _, action_count = policy.shape
    states = np.zeros((episodes, horizon + 1), dtype=int)
    actions = np.zeros((episodes, horizon), dtype=int)
    rewards = np.zeros((episodes, horizon), dtype=float)
    for stage in range(horizon):
        for episode in range(episodes):
            state = states[episode, stage]
            action = rng.choice(action_count, p=policy[stage, state])
            next_state = rng.choice(transition.shape[-1], p=transition[stage, state, action])
            states[episode, stage + 1] = next_state
            actions[episode, stage] = action
            rewards[episode, stage] = reward[stage, state, action, next_state]
    return states, actions, rewards


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/robust_bpo_frozenlake.json")
    parser.add_argument("--output", default="results/robust_bpo_frozenlake.json")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    env = gym.make(
        "FrozenLake-v1", map_name=config["map_name"], is_slippery=True
    )
    transition, reward = model_arrays(env, config["horizon"])
    stationary = epsilon_greedy_target(
        transition, reward, config["gamma"], config["epsilon"]
    )
    target = np.tile(stationary, (config["horizon"], 1, 1))
    pilot = target.copy()
    on_policy = tabular_pdis_moments(
        target, target, transition, reward, gamma=config["gamma"]
    ).second_moment[0, 0]
    oracle_behavior, oracle_recursion = exact_backward_certified_behavior(
        target,
        transition,
        reward,
        gamma=config["gamma"],
        grid_size=config["interpolation_grid_size"],
    )
    rng = np.random.default_rng(config["seed"])
    records = []
    for replicate in range(config["replicates"]):
        states, actions, rewards = simulate(
            pilot, transition, reward, config["sample_size"], rng
        )
        split = config["sample_size"] // 2
        design = stagewise_certified_behavior_from_pilot(
            states[:split],
            actions[:split],
            rewards[:split],
            target,
            pilot,
            reward_bound=1.0,
            gamma=config["gamma"],
            delta=config["delta"],
            grid_size=config["interpolation_grid_size"],
            interval_method="empirical_bernstein",
        )
        plugin_behavior = stagewise_plugin_behavior_from_pilot(
            states[:split],
            actions[:split],
            rewards[:split],
            target,
            pilot,
            reward_bound=1.0,
            gamma=config["gamma"],
            grid_size=config["interpolation_grid_size"],
        )
        exact = tabular_pdis_moments(
            target, design.behavior, transition, reward, gamma=config["gamma"]
        )
        plugin = tabular_pdis_moments(
            target, plugin_behavior, transition, reward, gamma=config["gamma"]
        ).second_moment[0, 0]
        direct_family = interpolated_behavior_family(
            target, plugin_behavior, config["direct_audit_interpolations"]
        )
        direct_audit = direct_pdis_variance_audit(
            states[split:],
            actions[split:],
            rewards[split:],
            target,
            direct_family,
            reward_bound=1.0,
            gamma=config["gamma"],
            delta=config["delta"],
            interval_method="empirical_bernstein",
        )
        direct_exact = tabular_pdis_moments(
            target,
            direct_audit.selected_behavior,
            transition,
            reward,
            gamma=config["gamma"],
        ).second_moment[0, 0]
        direct_truth = np.asarray(
            [
                tabular_pdis_moments(target, behavior, transition, reward, gamma=config["gamma"])
                .second_moment[0, 0]
                - on_policy
                for behavior in direct_family
            ]
        )
        direct_covered = bool(
            np.all(direct_audit.lower <= direct_truth + 1e-12)
            and np.all(direct_truth <= direct_audit.upper + 1e-12)
        )
        oracle_family = interpolated_behavior_family(
            target, oracle_behavior, config["direct_audit_interpolations"]
        )
        oracle_audit = direct_pdis_variance_audit(
            states[split:],
            actions[split:],
            rewards[split:],
            target,
            oracle_family,
            reward_bound=1.0,
            gamma=config["gamma"],
            delta=config["delta"],
            interval_method="empirical_bernstein",
        )
        oracle_selected_exact = tabular_pdis_moments(
            target,
            oracle_audit.selected_behavior,
            transition,
            reward,
            gamma=config["gamma"],
        ).second_moment[0, 0]
        oracle_truth = np.asarray(
            [
                tabular_pdis_moments(target, behavior, transition, reward, gamma=config["gamma"])
                .second_moment[0, 0]
                - on_policy
                for behavior in oracle_family
            ]
        )
        oracle_direct_covered = bool(
            np.all(oracle_audit.lower <= oracle_truth + 1e-12)
            and np.all(oracle_truth <= oracle_audit.upper + 1e-12)
        )
        covered = all(
            np.all(box.lower <= exact.continuation_moment[stage] + 1e-12)
            and np.all(exact.continuation_moment[stage] <= box.upper + 1e-12)
            for stage, box in enumerate(design.boxes)
        )
        records.append(
            {
                "replicate": replicate,
                "covered": bool(covered),
                "on_policy_second_moment": float(on_policy),
                "certified_second_moment": float(exact.second_moment[0, 0]),
                "plugin_second_moment": float(plugin),
                "certified_ratio": float(exact.second_moment[0, 0] / on_policy),
                "plugin_ratio": float(plugin / on_policy),
                "strict_certificate_cells": int(np.sum(design.strict_certificates)),
                "changed_cells": int(np.sum(design.interpolations > 0)),
                "mean_interpolation": float(np.mean(design.interpolations)),
                "covered_violation": bool(
                    exact.second_moment[0, 0] > on_policy + 1e-12 and covered
                ),
                "direct_covered": direct_covered,
                "direct_selected_index": direct_audit.selected_index,
                "direct_selected_interpolation": config["direct_audit_interpolations"][
                    direct_audit.selected_index
                ],
                "direct_strictly_certified": direct_audit.strictly_certified,
                "direct_second_moment": float(direct_exact),
                "direct_ratio": float(direct_exact / on_policy),
                "direct_covered_violation": bool(
                    direct_exact > on_policy + 1e-12 and direct_covered
                ),
                "oracle_direct_covered": oracle_direct_covered,
                "oracle_direct_selected_interpolation": config[
                    "direct_audit_interpolations"
                ][oracle_audit.selected_index],
                "oracle_direct_strictly_certified": oracle_audit.strictly_certified,
                "oracle_direct_ratio": float(oracle_selected_exact / on_policy),
            }
        )
    summary = {
        "coverage": float(np.mean([row["covered"] for row in records])),
        "covered_violation_rate": float(
            np.mean([row["covered_violation"] for row in records])
        ),
        "mean_certified_ratio": float(
            np.mean([row["certified_ratio"] for row in records])
        ),
        "mean_plugin_ratio": float(np.mean([row["plugin_ratio"] for row in records])),
        "mean_strict_certificate_cells": float(
            np.mean([row["strict_certificate_cells"] for row in records])
        ),
        "mean_changed_cells": float(np.mean([row["changed_cells"] for row in records])),
        "mean_interpolation": float(
            np.mean([row["mean_interpolation"] for row in records])
        ),
        "direct_coverage": float(np.mean([row["direct_covered"] for row in records])),
        "direct_strict_rate": float(
            np.mean([row["direct_strictly_certified"] for row in records])
        ),
        "direct_mean_ratio": float(np.mean([row["direct_ratio"] for row in records])),
        "direct_mean_selected_interpolation": float(
            np.mean([row["direct_selected_interpolation"] for row in records])
        ),
        "direct_covered_violation_rate": float(
            np.mean([row["direct_covered_violation"] for row in records])
        ),
        "oracle_direct_coverage": float(
            np.mean([row["oracle_direct_covered"] for row in records])
        ),
        "oracle_direct_strict_rate": float(
            np.mean([row["oracle_direct_strictly_certified"] for row in records])
        ),
        "oracle_direct_mean_ratio": float(
            np.mean([row["oracle_direct_ratio"] for row in records])
        ),
        "oracle_direct_mean_selected_interpolation": float(
            np.mean([row["oracle_direct_selected_interpolation"] for row in records])
        ),
    }
    output = {
        "config": config,
        "environment": "Gymnasium FrozenLake-v1, slippery 4x4",
        "on_policy_second_moment": float(on_policy),
        "oracle_second_moment": float(oracle_recursion.second_moment[0, 0]),
        "summary": summary,
        "records": records,
    }
    Path(args.output).write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
