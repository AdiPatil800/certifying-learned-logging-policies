#!/usr/bin/env python3
"""Coverage and non-vacuity gate for stagewise confidence-safe BPO."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.robust_bpo import (
    exact_backward_certified_behavior,
    stagewise_certified_behavior_from_pilot,
    stagewise_plugin_behavior_from_pilot,
    tabular_pdis_moments,
)


def simulate(pilot, transition, reward, episodes, rng):
    horizon, states, actions = pilot.shape
    if states == 1:
        state_log = np.zeros((episodes, horizon + 1), dtype=int)
        action_log = np.column_stack(
            [rng.choice(actions, size=episodes, p=pilot[stage, 0]) for stage in range(horizon)]
        )
        reward_log = np.empty((episodes, horizon), dtype=float)
        for stage in range(horizon):
            reward_log[:, stage] = reward[stage, 0, action_log[:, stage], 0]
        return state_log, action_log, reward_log
    state_log = np.zeros((episodes, horizon + 1), dtype=int)
    action_log = np.zeros((episodes, horizon), dtype=int)
    reward_log = np.zeros((episodes, horizon), dtype=float)
    for episode in range(episodes):
        for stage in range(horizon):
            state = state_log[episode, stage]
            action = rng.choice(actions, p=pilot[stage, state])
            next_state = rng.choice(states, p=transition[stage, state, action])
            action_log[episode, stage] = action
            reward_log[episode, stage] = reward[stage, state, action, next_state]
            state_log[episode, stage + 1] = next_state
    return state_log, action_log, reward_log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/robust_bpo_stagewise.json")
    parser.add_argument("--output", default="results/robust_bpo_stagewise.json")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    rng = np.random.default_rng(config["seed"])
    horizon = config["horizon"]
    target = np.tile(
        np.asarray(config["target_action_probabilities"], dtype=float),
        (horizon, 1, 1),
    )
    pilot = np.full_like(target, 0.5)
    transition = np.ones((horizon, 1, 2, 1), dtype=float)
    reward = np.zeros_like(transition)
    reward[:, 0, :, 0] = np.asarray(config["reward_by_action"], dtype=float)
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
    oracle = oracle_recursion.second_moment[0, 0]
    records = []
    for sample_size in config["sample_sizes"]:
        for replicate in range(config["replicates"]):
            states, actions, rewards = simulate(
                pilot, transition, reward, sample_size, rng
            )
            design = stagewise_certified_behavior_from_pilot(
                states,
                actions,
                rewards,
                target,
                pilot,
                reward_bound=max(config["reward_by_action"]),
                gamma=config["gamma"],
                delta=config["delta"],
                grid_size=config["interpolation_grid_size"],
                interval_method="empirical_bernstein",
            )
            plugin_behavior = stagewise_plugin_behavior_from_pilot(
                states,
                actions,
                rewards,
                target,
                pilot,
                reward_bound=max(config["reward_by_action"]),
                gamma=config["gamma"],
                grid_size=config["interpolation_grid_size"],
            )
            exact = tabular_pdis_moments(
                target, design.behavior, transition, reward, gamma=config["gamma"]
            )
            plugin = tabular_pdis_moments(
                target, plugin_behavior, transition, reward, gamma=config["gamma"]
            ).second_moment[0, 0]
            covered = all(
                np.all(box.lower <= exact.continuation_moment[stage] + 1e-12)
                and np.all(exact.continuation_moment[stage] <= box.upper + 1e-12)
                for stage, box in enumerate(design.boxes)
            )
            safe = exact.second_moment[0, 0]
            records.append(
                {
                    "sample_size": sample_size,
                    "replicate": replicate,
                    "covered": covered,
                    "strict_any": bool(np.any(design.strict_certificates)),
                    "strict_all": bool(np.all(design.strict_certificates)),
                    "on_policy_second_moment": float(on_policy),
                    "oracle_second_moment": float(oracle),
                    "certified_second_moment": float(safe),
                    "plugin_second_moment": float(plugin),
                    "certified_ratio": float(safe / on_policy),
                    "plugin_ratio": float(plugin / on_policy),
                    "certified_violation": bool(safe > on_policy + 1e-12),
                    "mean_interpolation": float(np.mean(design.interpolations)),
                }
            )
    summary = []
    for sample_size in config["sample_sizes"]:
        rows = [row for row in records if row["sample_size"] == sample_size]
        covered_rows = [row for row in rows if row["covered"]]
        summary.append(
            {
                "sample_size": sample_size,
                "coverage": float(np.mean([row["covered"] for row in rows])),
                "strict_any_rate": float(np.mean([row["strict_any"] for row in rows])),
                "strict_all_rate": float(np.mean([row["strict_all"] for row in rows])),
                "mean_certified_ratio": float(np.mean([row["certified_ratio"] for row in rows])),
                "mean_plugin_ratio": float(np.mean([row["plugin_ratio"] for row in rows])),
                "covered_violation_rate": float(
                    np.mean([row["certified_violation"] for row in covered_rows])
                ),
                "mean_interpolation": float(np.mean([row["mean_interpolation"] for row in rows])),
            }
        )
    output_path = Path(args.output)
    records_path = output_path.with_suffix(".records.jsonl")
    records_path.write_text(
        "".join(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n" for record in records)
    )
    output = {
        "config": config,
        "on_policy_second_moment": float(on_policy),
        "oracle_second_moment": float(oracle),
        "oracle_behavior": oracle_behavior.tolist(),
        "summary": summary,
        "records_count": len(records),
        "records_path": str(records_path),
    }
    output_path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
