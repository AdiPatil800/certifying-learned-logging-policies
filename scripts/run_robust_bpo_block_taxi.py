#!/usr/bin/env python3
"""Second public short-block gate on Gymnasium Taxi."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from scripts.run_robust_bpo_frozenlake import epsilon_greedy_target
from src.robust_bpo import (
    direct_block_variance_audit,
    interpolated_behavior_family,
    tabular_pdis_moments,
    variance_optimal_behavior,
)


def augmented_model(env, horizon):
    """Convert terminal transitions to one explicit absorbing state."""

    original_states = env.observation_space.n
    action_count = env.action_space.n
    absorbing = original_states
    state_count = original_states + 1
    transition = np.zeros((horizon, state_count, action_count, state_count))
    reward_numerator = np.zeros_like(transition)
    for state in range(original_states):
        for action in range(action_count):
            for probability, next_state, payoff, terminated in env.unwrapped.P[state][action]:
                destination = absorbing if terminated else next_state
                transition[:, state, action, destination] += probability
                reward_numerator[:, state, action, destination] += probability * payoff
    transition[:, absorbing, :, absorbing] = 1.0
    reward = np.divide(
        reward_numerator,
        transition,
        out=np.zeros_like(reward_numerator),
        where=transition > 0,
    )
    initial = np.zeros(state_count)
    initial[:original_states] = env.unwrapped.initial_state_distrib
    return transition, reward, initial, absorbing


def simulate(policy, transition, reward, initial, episodes, rng):
    """Vectorized simulator for Taxi's deterministic transition table."""

    horizon, state_count, action_count = policy.shape
    deterministic_next = np.argmax(transition, axis=-1)
    deterministic_reward = np.take_along_axis(
        reward, deterministic_next[..., None], axis=-1
    ).squeeze(-1)
    if not np.allclose(np.max(transition, axis=-1), 1.0):
        raise ValueError("Taxi gate expects deterministic transitions")
    states = np.zeros((episodes, horizon + 1), dtype=int)
    states[:, 0] = rng.choice(state_count, size=episodes, p=initial)
    actions = np.zeros((episodes, horizon), dtype=int)
    rewards = np.zeros((episodes, horizon), dtype=float)
    rows = np.arange(episodes)
    for stage in range(horizon):
        probabilities = policy[stage, states[:, stage]]
        uniforms = rng.random(episodes)
        sampled = np.sum(uniforms[:, None] > np.cumsum(probabilities, axis=1), axis=1)
        sampled = np.minimum(sampled, action_count - 1)
        actions[:, stage] = sampled
        rewards[:, stage] = deterministic_reward[stage, states[:, stage], sampled]
        states[:, stage + 1] = deterministic_next[stage, states[:, stage], sampled]
    return states, actions, rewards


def learn_design(states, actions, rewards, target, gamma, initial_support, minimum_count, shrinkage):
    episode_count, horizon = actions.shape
    state_count, action_count = target.shape[1:]
    future_return = np.zeros(episode_count)
    for stage in range(1, horizon):
        future_return += gamma ** (stage - 1) * rewards[:, stage]
    bootstrap = np.zeros(state_count)
    next_counts = np.zeros(state_count, dtype=int)
    np.add.at(bootstrap, states[:, 1], future_return)
    np.add.at(next_counts, states[:, 1], 1)
    bootstrap = np.divide(
        bootstrap,
        next_counts,
        out=np.zeros_like(bootstrap),
        where=next_counts > 0,
    )

    squared = (rewards[:, 0] + gamma * bootstrap[states[:, 1]]) ** 2
    moment_sum = np.zeros((state_count, action_count))
    counts = np.zeros((state_count, action_count), dtype=int)
    np.add.at(moment_sum, (states[:, 0], actions[:, 0]), squared)
    np.add.at(counts, (states[:, 0], actions[:, 0]), 1)
    moments = np.divide(
        moment_sum,
        counts,
        out=np.zeros_like(moment_sum),
        where=counts > 0,
    )
    target_block = target[:1]
    proposal = target_block.copy()
    eligible = initial_support & np.all(counts >= minimum_count, axis=1)
    for state in np.flatnonzero(eligible):
        oracle = variance_optimal_behavior(
            target_block[0, state], moments[state], probability_floor=1e-6
        )
        proposal[0, state] = (
            (1.0 - shrinkage) * target_block[0, state] + shrinkage * oracle
        )
    return bootstrap, proposal, moments, counts, eligible


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/robust_bpo_block_taxi.json")
    parser.add_argument("--output", default="results/robust_bpo_block_taxi.json")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    env = gym.make(config["environment"])
    transition, reward, initial, absorbing = augmented_model(env, config["horizon"])
    stationary = epsilon_greedy_target(
        transition, reward, config["gamma"], config["epsilon"]
    )
    stationary[absorbing] = 1.0 / env.action_space.n
    target = np.tile(stationary, (config["horizon"], 1, 1))
    target_block = target[:1]
    rng = np.random.default_rng(config["seed"])
    records = []
    maximum_audit = max(config["audit_sizes"])
    initial_support = initial > 0

    for replicate in range(config["replicates"]):
        train = simulate(
            target,
            transition,
            reward,
            initial,
            config["training_episodes"],
            rng,
        )
        bootstrap, proposal, moments, counts, eligible = learn_design(
            *train,
            target,
            config["gamma"],
            initial_support,
            config["minimum_action_count"],
            config["proposal_shrinkage"],
        )
        family = interpolated_behavior_family(
            target_block, proposal, config["candidate_interpolations"]
        )
        audit_data = simulate(
            target_block,
            transition[:1],
            reward[:1],
            initial,
            maximum_audit,
            rng,
        )
        baseline_by_state = tabular_pdis_moments(
            target_block,
            target_block,
            transition[:1],
            reward[:1],
            gamma=config["gamma"],
            terminal_value=bootstrap,
        ).second_moment[0]
        baseline = float(np.dot(initial, baseline_by_state))
        candidate_second = np.asarray(
            [
                np.dot(
                    initial,
                    tabular_pdis_moments(
                        target_block,
                        behavior,
                        transition[:1],
                        reward[:1],
                        gamma=config["gamma"],
                        terminal_value=bootstrap,
                    ).second_moment[0],
                )
                for behavior in family
            ]
        )
        truth = candidate_second - baseline
        for audit_size in config["audit_sizes"]:
            states, actions, rewards = audit_data
            audit = direct_block_variance_audit(
                states[:audit_size],
                actions[:audit_size],
                rewards[:audit_size],
                target_block,
                family,
                bootstrap,
                audit_policy=target_block,
                reward_bound=20.0,
                bootstrap_bound=float(np.max(np.abs(bootstrap))),
                gamma=config["gamma"],
                delta=config["delta"],
            )
            selected = candidate_second[audit.selected_index]
            covered = bool(
                np.all(audit.lower <= truth + 1e-10)
                and np.all(truth <= audit.upper + 1e-10)
            )
            records.append(
                {
                    "replicate": replicate,
                    "audit_size": audit_size,
                    "covered": covered,
                    "strictly_certified": audit.strictly_certified,
                    "selected_interpolation": config["candidate_interpolations"][audit.selected_index],
                    "selected_ratio": float(selected / baseline),
                    "covered_violation": bool(covered and selected > baseline + 1e-10),
                    "eligible_initial_states": int(np.sum(eligible)),
                    "initial_support_states": int(np.sum(initial_support)),
                    "baseline_second_moment": baseline,
                    "true_differences": truth.tolist(),
                    "audit_lower": audit.lower.tolist(),
                    "audit_upper": audit.upper.tolist(),
                }
            )

    summary = {}
    for audit_size in config["audit_sizes"]:
        rows = [row for row in records if row["audit_size"] == audit_size]
        summary[str(audit_size)] = {
            "coverage": float(np.mean([row["covered"] for row in rows])),
            "strict_rate": float(np.mean([row["strictly_certified"] for row in rows])),
            "mean_selected_ratio": float(np.mean([row["selected_ratio"] for row in rows])),
            "mean_selected_interpolation": float(
                np.mean([row["selected_interpolation"] for row in rows])
            ),
            "mean_eligible_initial_states": float(
                np.mean([row["eligible_initial_states"] for row in rows])
            ),
            "covered_violation_rate": float(
                np.mean([row["covered_violation"] for row in rows])
            ),
        }
    output = {
        "config": config,
        "environment": config["environment"],
        "absorbing_state": int(absorbing),
        "design_information": "training trajectories only",
        "selection_information": "independent audit trajectories only",
        "model_usage": "exact evaluation only; excluded from design and selection",
        "summary": summary,
        "records": records,
    }
    Path(args.output).write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
