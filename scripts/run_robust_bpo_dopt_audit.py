#!/usr/bin/env python3
"""Audit learned Doubly Optimal behavior proposals on a controlled MDP.

The proposal and action-dependent baseline implement the tabular specialization
of Liu, Chen, and Zhang (ICLR 2025).  Training uses only offline transition
tuples.  Candidate selection uses fresh on-policy trajectories, and exact true
moments are accessed only after selection for evaluation and coverage checks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.robust_bpo import (
    anytime_betting_audit,
    anytime_empirical_bernstein_audit,
    baseline_pdis_structural_ranges,
    budget_aware_variance_audit,
    direct_baseline_pdis_variance_audit,
    finite_family_paired_audit,
    separate_second_moment_audit,
    tabular_baseline_pdis_moments,
    tabular_doubly_optimal_design,
    tabular_pdis_moments,
)


def build_problem(config: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    horizon, states, actions = 2, 2, 2
    target = np.empty((horizon, states, actions), dtype=float)
    target[:] = np.asarray(config["target_action_probabilities"], dtype=float)
    transition = np.zeros((horizon, states, actions, states), dtype=float)
    reward = np.zeros_like(transition)
    high_probabilities = np.asarray(config["transition_to_high_value_state"], dtype=float)
    for state in range(states):
        for action in range(actions):
            transition[0, state, action] = [
                1.0 - high_probabilities[action],
                high_probabilities[action],
            ]
    transition[1, :, :, 0] = 1.0
    reward[1, 1, :, 0] = 1.0
    return target, transition, reward


def fit_empirical_model(
    transition: np.ndarray,
    reward: np.ndarray,
    samples_per_cell: int,
    pseudocount: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    estimate = transition.copy()
    sampled_counts = np.zeros_like(transition, dtype=int)
    for state in range(transition.shape[1]):
        for action in range(transition.shape[2]):
            counts = rng.multinomial(samples_per_cell, transition[0, state, action])
            sampled_counts[0, state, action] = counts
            estimate[0, state, action] = (counts + pseudocount) / (
                samples_per_cell + pseudocount * transition.shape[-1]
            )
    return estimate, reward.copy(), sampled_counts


def simulate_target(
    target: np.ndarray,
    transition: np.ndarray,
    reward: np.ndarray,
    episodes: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    horizon, _, action_count = target.shape
    states = np.zeros((episodes, horizon + 1), dtype=int)
    actions = np.zeros((episodes, horizon), dtype=int)
    rewards = np.zeros((episodes, horizon), dtype=float)
    for stage in range(horizon):
        for episode in range(episodes):
            state = states[episode, stage]
            action = rng.choice(action_count, p=target[stage, state])
            next_state = rng.choice(
                transition.shape[-1], p=transition[stage, state, action]
            )
            actions[episode, stage] = action
            rewards[episode, stage] = reward[stage, state, action, next_state]
            states[episode, stage + 1] = next_state
    return states, actions, rewards


def mean_interval(values: list[float]) -> list[float]:
    array = np.asarray(values, dtype=float)
    mean = float(array.mean())
    if len(array) < 2:
        return [mean, mean]
    radius = 1.9842169515 * float(array.std(ddof=1)) / np.sqrt(len(array))
    return [mean - radius, mean + radius]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/robust_bpo_dopt_audit.json")
    parser.add_argument("--output", default="results/robust_bpo_dopt_audit.json")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    target, transition, reward = build_problem(config)
    rng = np.random.default_rng(config["seed"])

    raw = tabular_pdis_moments(target, target, transition, reward)
    target_mean = float(raw.value[0, 0])
    raw_variance = float(raw.second_moment[0, 0] - target_mean**2)
    oracle_design = tabular_doubly_optimal_design(
        target,
        transition,
        reward,
        target_mixture=config["target_mixture"],
    )
    oracle_moments = tabular_baseline_pdis_moments(
        target,
        oracle_design.behavior,
        transition,
        reward,
        oracle_design.baseline,
    )
    oracle_ratio = float(
        (oracle_moments.second_moment[0, 0] - target_mean**2) / raw_variance
    )
    records: list[dict] = []
    max_audit = max(config["audit_sample_sizes"])
    initial_support = np.array([True, False])

    for training_size in config["training_transitions_per_cell"]:
        for replicate in range(config["replicates"]):
            fitted_transition, fitted_reward, fitted_counts = fit_empirical_model(
                transition,
                reward,
                training_size,
                config["dirichlet_pseudocount"],
                rng,
            )
            design = tabular_doubly_optimal_design(
                target,
                fitted_transition,
                fitted_reward,
                target_mixture=config["target_mixture"],
            )
            family = np.stack(
                [target]
                + [
                    (1.0 - interpolation) * target
                    + interpolation * design.behavior
                    for interpolation in config["interpolations"]
                ]
            )
            exact_variance_ratios = [1.0]
            exact_differences = [0.0]
            for candidate in family[1:]:
                moments = tabular_baseline_pdis_moments(
                    target, candidate, transition, reward, design.baseline
                )
                variance = float(moments.second_moment[0, 0] - target_mean**2)
                exact_variance_ratios.append(variance / raw_variance)
                exact_differences.append(variance - raw_variance)
            plugin_ratio = exact_variance_ratios[-1]
            declared_lower, declared_upper = baseline_pdis_structural_ranges(
                target,
                family,
                design.baseline,
                transition > 0,
                reward,
                initial_support,
                raw_on_policy_fallback=True,
            )
            audit_states, audit_actions, audit_rewards = simulate_target(
                target, transition, reward, max_audit, rng
            )
            for audit_size in config["audit_sample_sizes"]:
                audit = direct_baseline_pdis_variance_audit(
                    audit_states[:audit_size],
                    audit_actions[:audit_size],
                    audit_rewards[:audit_size],
                    target,
                    family,
                    design.baseline,
                    reward_bound=1.0,
                    baseline_bound=1.0,
                    delta=config["delta"],
                    declared_lower_bounds=declared_lower,
                    declared_upper_bounds=declared_upper,
                    raw_on_policy_fallback=True,
                    return_paired_samples=(
                        config.get("anytime_audit", False) and audit_size == max_audit
                    ),
                )
                exact = np.asarray(exact_differences)
                covered = bool(np.all(audit.lower <= exact + 1e-12) and np.all(exact <= audit.upper + 1e-12))
                selected_ratio = exact_variance_ratios[audit.selected_index]
                naive_index = int(np.argmin(audit.empirical_differences))
                anytime = None
                betting = None
                separate = None
                paired_hoeffding = None
                budget_results = None
                if audit.paired_samples is not None:
                    anytime = anytime_empirical_bernstein_audit(
                        audit.paired_samples,
                        audit.deterministic_lower_bounds,
                        audit.deterministic_upper_bounds,
                        delta=config["delta"],
                    )
                    betting = anytime_betting_audit(
                        audit.paired_samples,
                        audit.deterministic_lower_bounds,
                        audit.deterministic_upper_bounds,
                        delta=config["delta"],
                    )
                    paired_hoeffding = finite_family_paired_audit(
                        audit.paired_samples,
                        audit.deterministic_lower_bounds,
                        audit.deterministic_upper_bounds,
                        delta=config["delta"],
                        interval_method="hoeffding",
                    )
                    target_returns = np.sum(audit_rewards[:audit_size], axis=1)
                    target_second = target_returns**2
                    target_second_bound = float(audit_rewards.shape[1] ** 2)
                    candidate_second = np.maximum(
                        0.0, audit.paired_samples + target_second[None, :]
                    )
                    candidate_second_upper = (
                        audit.deterministic_upper_bounds + target_second_bound
                    )
                    separate = separate_second_moment_audit(
                        candidate_second,
                        target_second,
                        np.zeros(len(candidate_second_upper)),
                        candidate_second_upper,
                        (0.0, target_second_bound),
                        delta=config["delta"],
                    )
                    budget_results = {}
                    for deployment_budget in config.get("deployment_budgets", []):
                        budget = budget_aware_variance_audit(
                            candidate_second[1:],
                            target_second,
                            target_returns,
                            (
                                np.zeros(len(candidate_second_upper) - 1),
                                candidate_second_upper[1:],
                            ),
                            (0.0, target_second_bound),
                            (0.0, float(audit_rewards.shape[1])),
                            audit_budget=audit_size,
                            deployment_budget=deployment_budget,
                            delta=config["delta"],
                        )
                        budget_results[str(deployment_budget)] = {
                            "strictly_certified": budget.strictly_certified,
                            "selected_index": (
                                budget.selected_index + 1
                                if budget.selected_index is not None
                                else 0
                            ),
                        }
                records.append(
                    {
                        "training_transitions_per_cell": training_size,
                        "audit_sample_size": audit_size,
                        "replicate": replicate,
                        "plugin_variance_ratio": plugin_ratio,
                        "plugin_worse_than_on_policy": bool(plugin_ratio > 1.0 + 1e-12),
                        "start_action0_high_state_count": int(fitted_counts[0, 0, 0, 1]),
                        "start_action1_high_state_count": int(fitted_counts[0, 0, 1, 1]),
                        "plugin_start_action1_probability": float(design.behavior[0, 0, 1]),
                        "selected_index": audit.selected_index,
                        "selected_variance_ratio": selected_ratio,
                        "strictly_certified": audit.strictly_certified,
                        "simultaneous_coverage": covered,
                        "covered_harmful_selection": bool(covered and selected_ratio > 1.0 + 1e-12),
                        "upper_endpoint": float(audit.upper[audit.selected_index]),
                        "naive_selected_index": naive_index,
                        "naive_selected_variance_ratio": exact_variance_ratios[naive_index],
                        "naive_harmful_selection": bool(
                            exact_variance_ratios[naive_index] > 1.0 + 1e-12
                        ),
                        "anytime_stopping_sample_size": (
                            anytime.stopping_sample_size if anytime is not None else None
                        ),
                        "anytime_selected_index": (
                            anytime.selected_index if anytime is not None else None
                        ),
                        "anytime_selected_variance_ratio": (
                            exact_variance_ratios[anytime.selected_index]
                            if anytime is not None and anytime.strictly_certified
                            else (1.0 if anytime is not None else None)
                        ),
                        "anytime_strictly_certified": (
                            anytime.strictly_certified if anytime is not None else None
                        ),
                        "betting_stopping_sample_size": (
                            betting.stopping_sample_size if betting is not None else None
                        ),
                        "betting_selected_index": (
                            betting.selected_index if betting is not None else None
                        ),
                        "betting_selected_variance_ratio": (
                            exact_variance_ratios[betting.selected_index]
                            if betting is not None and betting.strictly_certified
                            else (1.0 if betting is not None else None)
                        ),
                        "betting_strictly_certified": (
                            betting.strictly_certified if betting is not None else None
                        ),
                        "separate_second_moment_strictly_certified": (
                            separate.strictly_certified if separate is not None else None
                        ),
                        "paired_hoeffding_strictly_certified": (
                            paired_hoeffding.strictly_certified
                            if paired_hoeffding is not None
                            else None
                        ),
                        "budget_aware": budget_results,
                    }
                )

    summary = []
    for training_size in config["training_transitions_per_cell"]:
        for audit_size in config["audit_sample_sizes"]:
            rows = [
                row
                for row in records
                if row["training_transitions_per_cell"] == training_size
                and row["audit_sample_size"] == audit_size
            ]
            plugin = [row["plugin_variance_ratio"] for row in rows]
            selected = [row["selected_variance_ratio"] for row in rows]
            missed_rare = [row["start_action0_high_state_count"] == 0 for row in rows]
            harmful = [row["plugin_worse_than_on_policy"] for row in rows]
            harmful_given_missed = [
                is_harmful
                for is_harmful, was_missed in zip(harmful, missed_rare)
                if was_missed
            ]
            summary.append(
                {
                    "training_transitions_per_cell": training_size,
                    "audit_sample_size": audit_size,
                    "plugin_mean_variance_ratio": float(np.mean(plugin)),
                    "plugin_mean_ratio_95_t_interval": mean_interval(plugin),
                    "plugin_worse_rate": float(np.mean([row["plugin_worse_than_on_policy"] for row in rows])),
                    "action0_rare_transition_miss_rate": float(np.mean(missed_rare)),
                    "plugin_worse_rate_given_action0_miss": float(np.mean(harmful_given_missed)) if harmful_given_missed else 0.0,
                    "plugin_ratio_95th_percentile": float(np.quantile(plugin, 0.95)),
                    "strict_decision_rate": float(np.mean([row["strictly_certified"] for row in rows])),
                    "selected_mean_variance_ratio": float(np.mean(selected)),
                    "selected_mean_ratio_95_t_interval": mean_interval(selected),
                    "simultaneous_coverage": float(np.mean([row["simultaneous_coverage"] for row in rows])),
                    "covered_harmful_selection_rate": float(np.mean([row["covered_harmful_selection"] for row in rows])),
                    "naive_mean_variance_ratio": float(
                        np.mean([row["naive_selected_variance_ratio"] for row in rows])
                    ),
                    "naive_harmful_selection_rate": float(
                        np.mean([row["naive_harmful_selection"] for row in rows])
                    ),
                }
            )

    anytime_summary = []
    betting_summary = []
    separate_summary = []
    paired_hoeffding_summary = []
    budget_summary = []
    if config.get("anytime_audit", False):
        for training_size in config["training_transitions_per_cell"]:
            rows = [
                row
                for row in records
                if row["training_transitions_per_cell"] == training_size
                and row["audit_sample_size"] == max_audit
            ]
            stops = [
                row["anytime_stopping_sample_size"]
                for row in rows
                if row["anytime_stopping_sample_size"] is not None
            ]
            anytime_summary.append(
                {
                    "training_transitions_per_cell": training_size,
                    "maximum_audit_sample_size": max_audit,
                    "strict_rate": float(
                        np.mean([row["anytime_strictly_certified"] for row in rows])
                    ),
                    "median_stopping_sample_size_among_strict": (
                        float(np.median(stops)) if stops else None
                    ),
                    "mean_selected_variance_ratio_with_fallback": float(
                        np.mean([row["anytime_selected_variance_ratio"] for row in rows])
                    ),
                    "harmful_selection_rate": float(
                        np.mean(
                            [
                                row["anytime_selected_variance_ratio"] > 1.0 + 1e-12
                                for row in rows
                            ]
                        )
                    ),
                }
            )
            betting_stops = [
                row["betting_stopping_sample_size"]
                for row in rows
                if row["betting_stopping_sample_size"] is not None
            ]
            betting_summary.append(
                {
                    "training_transitions_per_cell": training_size,
                    "maximum_audit_sample_size": max_audit,
                    "strict_rate": float(
                        np.mean([row["betting_strictly_certified"] for row in rows])
                    ),
                    "median_stopping_sample_size_among_strict": (
                        float(np.median(betting_stops)) if betting_stops else None
                    ),
                    "mean_selected_variance_ratio_with_fallback": float(
                        np.mean([row["betting_selected_variance_ratio"] for row in rows])
                    ),
                    "harmful_selection_rate": float(
                        np.mean(
                            [
                                row["betting_selected_variance_ratio"] > 1.0 + 1e-12
                                for row in rows
                            ]
                        )
                    ),
                }
            )
            separate_summary.append(
                {
                    "training_transitions_per_cell": training_size,
                    "maximum_audit_sample_size": max_audit,
                    "strict_rate": float(
                        np.mean(
                            [row["separate_second_moment_strictly_certified"] for row in rows]
                        )
                    ),
                }
            )
            paired_hoeffding_summary.append(
                {
                    "training_transitions_per_cell": training_size,
                    "maximum_audit_sample_size": max_audit,
                    "strict_rate": float(
                        np.mean(
                            [row["paired_hoeffding_strictly_certified"] for row in rows]
                        )
                    ),
                }
            )
            for deployment_budget in config.get("deployment_budgets", []):
                budget_summary.append(
                    {
                        "training_transitions_per_cell": training_size,
                        "audit_sample_size": max_audit,
                        "deployment_budget": deployment_budget,
                        "strict_rate": float(
                            np.mean(
                                [
                                    row["budget_aware"][str(deployment_budget)][
                                        "strictly_certified"
                                    ]
                                    for row in rows
                                ]
                            )
                        ),
                    }
                )

    output = {
        "config": config,
        "problem": {
            "description": "two-stage stochastic fork with deterministic terminal reward",
            "raw_on_policy_variance": raw_variance,
            "target_mean": target_mean,
            "oracle_dopt_variance_ratio": oracle_ratio,
            "oracle_stage0_behavior": oracle_design.behavior[0, 0].tolist(),
        },
        "summary": summary,
        "anytime_summary": anytime_summary,
        "betting_summary": betting_summary,
        "separate_second_moment_summary": separate_summary,
        "paired_hoeffding_summary": paired_hoeffding_summary,
        "budget_aware_summary": budget_summary,
        "records": records,
    }
    Path(args.output).write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"problem": output["problem"], "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
