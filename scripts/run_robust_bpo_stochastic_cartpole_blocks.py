#!/usr/bin/env python3
"""Sequential continuous-state audit with stochastic CartPole blocks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta, binomtest

from src.robust_bpo import (
    anytime_betting_audit,
    budget_aware_variance_audit,
    finite_family_paired_audit,
    separate_second_moment_audit,
)


def design_features(states: np.ndarray) -> np.ndarray:
    scale = np.array([2.4, 2.5, 0.2095, 3.0])
    normalized = np.tanh(np.asarray(states, dtype=float) / scale)
    columns = [np.ones(len(normalized)), normalized]
    columns.extend(normalized[:, index] ** 2 for index in range(4))
    columns.extend(
        normalized[:, first] * normalized[:, second]
        for first in range(4)
        for second in range(first + 1, 4)
    )
    return np.column_stack(columns)


def policy_features(states: np.ndarray) -> np.ndarray:
    states = np.asarray(states, dtype=float)
    return np.column_stack(
        [
            np.ones(len(states)),
            np.tanh(states[:, 2] / 0.16),
            np.tanh(states[:, 3] / 1.5),
        ]
    )


def target_probabilities(states: np.ndarray) -> np.ndarray:
    features = policy_features(states)
    logits = features @ np.array([0.0, 2.2, 0.7])
    action_one = 0.1 + 0.8 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    return np.column_stack([1.0 - action_one, action_one])


def stochastic_cartpole_step(
    states: np.ndarray, actions: np.ndarray, rng: np.random.Generator, config: dict
) -> np.ndarray:
    gravity, masscart, masspole, half_length, tau = 9.8, 1.0, 0.1, 0.5, 0.02
    total_mass = masspole + masscart
    polemass_length = masspole * half_length
    x, x_dot, theta, theta_dot = states.T
    force = (2.0 * actions - 1.0) * 10.0
    force *= 1.0 + rng.normal(0.0, config["dynamics_force_noise_sd"], len(states))
    costheta, sintheta = np.cos(theta), np.sin(theta)
    temp = (force + polemass_length * theta_dot**2 * sintheta) / total_mass
    theta_acc = (gravity * sintheta - costheta * temp) / (
        half_length * (4.0 / 3.0 - masspole * costheta**2 / total_mass)
    )
    x_acc = temp - polemass_length * theta_acc * costheta / total_mass
    next_states = np.column_stack(
        [
            x + tau * x_dot,
            x_dot + tau * x_acc,
            theta + tau * theta_dot,
            theta_dot + tau * theta_acc,
        ]
    )
    next_states += rng.normal(
        0.0, np.asarray(config["dynamics_state_noise_sd"]), next_states.shape
    )
    return np.clip(next_states, [-3.0, -4.0, -0.35, -5.0], [3.0, 4.0, 0.35, 5.0])


def reward_probability(
    states: np.ndarray, actions: np.ndarray, next_states: np.ndarray
) -> np.ndarray:
    alignment = (2.0 * actions - 1.0) * (
        2.5 * states[:, 2] + 0.6 * states[:, 3]
    )
    stability = 1.2 - 3.0 * np.abs(next_states[:, 2])
    logits = alignment + stability
    return 0.05 + 0.90 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))


def bootstrap_probability(states: np.ndarray) -> np.ndarray:
    logits = 1.0 - 4.0 * np.abs(states[:, 2]) - 0.4 * np.abs(states[:, 3])
    return 0.1 + 0.8 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))


def sample_actions(probabilities: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return (rng.random(len(probabilities)) < probabilities[:, 1]).astype(int)


def rollout(
    sample_count: int,
    block_length: int,
    rng: np.random.Generator,
    config: dict,
    policy,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    states = np.empty((sample_count, block_length + 1, 4), dtype=float)
    actions = np.empty((sample_count, block_length), dtype=int)
    rewards = np.empty((sample_count, block_length), dtype=float)
    policy_probability = np.empty((sample_count, block_length), dtype=float)
    states[:, 0] = rng.uniform(-0.05, 0.05, size=(sample_count, 4))
    reward_scale = config["reward_total_bound"] / block_length
    for stage in range(block_length):
        probabilities = policy(stage, states[:, stage])
        action = sample_actions(probabilities, rng)
        next_state = stochastic_cartpole_step(states[:, stage], action, rng, config)
        outcome = rng.binomial(
            1, reward_probability(states[:, stage], action, next_state)
        )
        actions[:, stage] = action
        rewards[:, stage] = reward_scale * outcome
        policy_probability[:, stage] = probabilities[np.arange(sample_count), action]
        states[:, stage + 1] = next_state
    return states, actions, rewards, policy_probability


def ridge(features: np.ndarray, targets: np.ndarray, penalty: float) -> np.ndarray:
    gram = features.T @ features + penalty * np.eye(features.shape[1])
    return np.linalg.solve(gram, features.T @ targets)


def fit_design(
    states: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    rng: np.random.Generator,
    config: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    terminal_features = design_features(states[:, -1])
    bootstrap_labels = config["bootstrap_bound"] * rng.binomial(
        1, bootstrap_probability(states[:, -1])
    )
    bootstrap_coefficients = ridge(
        terminal_features, bootstrap_labels, config["ridge_penalty"]
    )
    bootstrap = np.clip(
        terminal_features @ bootstrap_coefficients, 0.0, config["bootstrap_bound"]
    )
    block_length = actions.shape[1]
    continuation = bootstrap
    targets = np.empty_like(rewards)
    for stage in range(block_length - 1, -1, -1):
        continuation = rewards[:, stage] + config["gamma"] * continuation
        targets[:, stage] = continuation
    coefficient_count = design_features(states[:, 0]).shape[1]
    moment_coefficients = np.zeros((block_length, 2, coefficient_count))
    full_values = rewards @ (config["gamma"] ** np.arange(block_length)) + (
        config["gamma"] ** block_length * bootstrap
    )
    gradient_labels = np.sum(score_vectors(states, actions, full_values) ** 2, axis=1)
    gradient_moment_coefficients = np.zeros_like(moment_coefficients)
    for stage in range(block_length):
        features = design_features(states[:, stage])
        for action in range(2):
            selected = actions[:, stage] == action
            moment_coefficients[stage, action] = ridge(
                features[selected], targets[selected, stage] ** 2, config["ridge_penalty"]
            )
            gradient_moment_coefficients[stage, action] = ridge(
                features[selected], gradient_labels[selected], config["ridge_penalty"]
            )
    return bootstrap_coefficients, moment_coefficients, gradient_moment_coefficients


def bootstrap_value(states: np.ndarray, coefficients: np.ndarray, config: dict) -> np.ndarray:
    return np.clip(
        design_features(states) @ coefficients, 0.0, config["bootstrap_bound"]
    )


def candidate_family(
    stage: int,
    states: np.ndarray,
    moment_coefficients: np.ndarray,
    ratio_cap: float,
    interpolations: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    target = target_probabilities(states)
    moments = np.maximum(
        design_features(states) @ moment_coefficients[stage].T, 1e-8
    )
    raw = target * np.sqrt(moments)
    raw /= raw.sum(axis=1, keepdims=True)
    clipped_ratio = np.clip(raw / target, 1.0 / ratio_cap, ratio_cap)
    banded = target * clipped_ratio
    banded /= banded.sum(axis=1, keepdims=True)
    family = (
        (1.0 - interpolations[:, None, None]) * target[None, :, :]
        + interpolations[:, None, None] * banded[None, :, :]
    )
    lower = 1.0 - interpolations + interpolations / ratio_cap**2
    upper = 1.0 - interpolations + interpolations * ratio_cap**2
    return family, lower, upper


def target_values(
    states: np.ndarray,
    rewards: np.ndarray,
    bootstrap_coefficients: np.ndarray,
    config: dict,
) -> np.ndarray:
    block_length = rewards.shape[1]
    discounts = config["gamma"] ** np.arange(block_length)
    return rewards @ discounts + config["gamma"] ** block_length * bootstrap_value(
        states[:, -1], bootstrap_coefficients, config
    )


def family_path_ratios(
    states: np.ndarray,
    actions: np.ndarray,
    moment_coefficients: np.ndarray,
    ratio_cap: float,
    interpolations: np.ndarray,
    audit_probabilities: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    candidate_count = len(interpolations)
    sample_count, block_length = actions.shape
    candidate_to_target = np.ones((candidate_count, sample_count))
    target_to_audit = np.ones(sample_count)
    for stage in range(block_length):
        family, lower, upper = candidate_family(
            stage, states[:, stage], moment_coefficients, ratio_cap, interpolations
        )
        target = target_probabilities(states[:, stage])
        row = np.arange(sample_count)
        candidate_to_target *= family[:, row, actions[:, stage]] / target[
            row, actions[:, stage]
        ][None, :]
        if audit_probabilities is not None:
            target_to_audit *= target[row, actions[:, stage]] / audit_probabilities[
                :, stage
            ]
    return candidate_to_target, target_to_audit, lower, upper


def score_vectors(states: np.ndarray, actions: np.ndarray, values: np.ndarray) -> np.ndarray:
    sample_count, block_length = actions.shape
    scores = np.zeros((sample_count, 3))
    for stage in range(block_length):
        features = policy_features(states[:, stage])
        action_one = target_probabilities(states[:, stage])[:, 1]
        scores += (actions[:, stage] - action_one)[:, None] * features
    return values[:, None] * scores / block_length


def paired_objects(
    states: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    bootstrap_coefficients: np.ndarray,
    moment_coefficients: np.ndarray,
    ratio_cap: float,
    interpolations: np.ndarray,
    config: dict,
    audit_probabilities: np.ndarray | None = None,
) -> dict:
    values = target_values(states, rewards, bootstrap_coefficients, config)
    candidate_to_target, target_to_audit, lower, upper = family_path_ratios(
        states,
        actions,
        moment_coefficients,
        ratio_cap,
        interpolations,
        audit_probabilities,
    )
    candidate_to_audit = candidate_to_target * target_to_audit[None, :]
    candidate_estimator_multiplier = 1.0 / candidate_to_target
    scalar_candidate_second = (
        candidate_to_audit * (candidate_estimator_multiplier * values[None, :]) ** 2
    )
    scalar_target_second = target_to_audit * values**2
    scalar_paired = scalar_candidate_second - scalar_target_second[None, :]
    gradients = score_vectors(states, actions, values)
    gradient_norm = np.sum(gradients**2, axis=1)
    gradient_candidate_second = (
        candidate_to_audit * candidate_estimator_multiplier**2 * gradient_norm[None, :]
    )
    gradient_target_second = target_to_audit * gradient_norm
    gradient_paired = gradient_candidate_second - gradient_target_second[None, :]

    block_length = actions.shape[1]
    value_bound = config["reward_total_bound"] * sum(
        config["gamma"] ** stage / block_length for stage in range(block_length)
    ) + config["gamma"] ** block_length * config["bootstrap_bound"]
    path_lower = lower**block_length
    path_upper = upper**block_length
    scalar_lower = np.minimum(0.0, 1.0 / path_upper - 1.0) * value_bound**2
    scalar_upper = np.maximum(0.0, 1.0 / path_lower - 1.0) * value_bound**2
    gradient_bound = 3.0 * value_bound**2
    gradient_lower = np.minimum(0.0, 1.0 / path_upper - 1.0) * gradient_bound
    gradient_upper = np.maximum(0.0, 1.0 / path_lower - 1.0) * gradient_bound
    return {
        "values": values,
        "gradients": gradients,
        "candidate_to_target": candidate_to_target,
        "scalar_candidate_second": scalar_candidate_second,
        "scalar_target_second": scalar_target_second,
        "scalar_paired": scalar_paired,
        "gradient_paired": gradient_paired,
        "scalar_lower": scalar_lower,
        "scalar_upper": scalar_upper,
        "gradient_lower": gradient_lower,
        "gradient_upper": gradient_upper,
        "scalar_candidate_upper": value_bound**2 / path_lower,
        "scalar_target_upper": value_bound**2,
    }


def interval_rate(successes: int, trials: int, alpha: float = 0.05) -> list[float]:
    lower = 0.0 if successes == 0 else float(beta.ppf(alpha / 2, successes, trials - successes + 1))
    upper = 1.0 if successes == trials else float(beta.ppf(1 - alpha / 2, successes + 1, trials - successes))
    return [lower, upper]


def distribution_summary(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "iqr": [float(np.quantile(array, 0.25)), float(np.quantile(array, 0.75))],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/robust_bpo_stochastic_cartpole_blocks.json")
    parser.add_argument("--output", default="results/robust_bpo_stochastic_cartpole_blocks.json")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    interpolations = np.asarray(config["candidate_interpolations"], dtype=float)
    maximum_audit = max(config["audit_sample_sizes"])
    records = []
    sensitivity = []

    for proposal_seed in range(config["proposal_seeds"]):
        for block_length in config["block_lengths"]:
            seed = config["seed"] + 100000 * proposal_seed + 1000 * block_length
            rng = np.random.default_rng(seed)
            target_policy = lambda stage, states: target_probabilities(states)
            train_states, train_actions, train_rewards, _ = rollout(
                config["training_trajectories"], block_length, rng, config, target_policy
            )
            bootstrap_coefficients, moment_coefficients, gradient_moment_coefficients = fit_design(
                train_states, train_actions, train_rewards, rng, config
            )
            audit_states, audit_actions, audit_rewards, _ = rollout(
                maximum_audit, block_length, rng, config, target_policy
            )
            audit = paired_objects(
                audit_states,
                audit_actions,
                audit_rewards,
                bootstrap_coefficients,
                moment_coefficients,
                config["ratio_cap"],
                interpolations,
                config,
            )
            gradient_audit_object = paired_objects(
                audit_states,
                audit_actions,
                audit_rewards,
                bootstrap_coefficients,
                gradient_moment_coefficients,
                config["ratio_cap"],
                interpolations,
                config,
            )
            evaluation_states, evaluation_actions, evaluation_rewards, _ = rollout(
                config["evaluation_trajectories"], block_length, rng, config, target_policy
            )
            evaluation = paired_objects(
                evaluation_states,
                evaluation_actions,
                evaluation_rewards,
                bootstrap_coefficients,
                moment_coefficients,
                config["ratio_cap"],
                interpolations,
                config,
            )
            gradient_evaluation = paired_objects(
                evaluation_states,
                evaluation_actions,
                evaluation_rewards,
                bootstrap_coefficients,
                gradient_moment_coefficients,
                config["ratio_cap"],
                interpolations,
                config,
            )
            scalar_mean = float(np.mean(evaluation["values"]))
            scalar_baseline_variance = float(np.var(evaluation["values"], ddof=0))
            scalar_differences = evaluation["scalar_paired"].mean(axis=1)
            scalar_ratios = (scalar_baseline_variance + scalar_differences) / scalar_baseline_variance
            gradient_mean = evaluation["gradients"].mean(axis=0)
            gradient_baseline_risk = float(
                np.mean(np.sum(evaluation["gradients"] ** 2, axis=1))
                - np.sum(gradient_mean**2)
            )
            gradient_differences = gradient_evaluation["gradient_paired"].mean(axis=1)
            gradient_ratios = (
                gradient_baseline_risk + gradient_differences
            ) / gradient_baseline_risk

            block_records = []
            final_scalar_cert = None
            final_gradient_cert = None
            for audit_size in config["audit_sample_sizes"]:
                scalar_cert = finite_family_paired_audit(
                    audit["scalar_paired"][:, :audit_size],
                    audit["scalar_lower"],
                    audit["scalar_upper"],
                    delta=config["delta"],
                )
                gradient_cert = finite_family_paired_audit(
                    gradient_audit_object["gradient_paired"][:, :audit_size],
                    gradient_audit_object["gradient_lower"],
                    gradient_audit_object["gradient_upper"],
                    delta=config["delta"],
                )
                hoeffding = finite_family_paired_audit(
                    audit["scalar_paired"][:, :audit_size],
                    audit["scalar_lower"],
                    audit["scalar_upper"],
                    delta=config["delta"],
                    interval_method="hoeffding",
                )
                separate = separate_second_moment_audit(
                    audit["scalar_candidate_second"][:, :audit_size],
                    audit["scalar_target_second"][:audit_size],
                    np.zeros(len(interpolations)),
                    audit["scalar_candidate_upper"],
                    (0.0, audit["scalar_target_upper"]),
                    delta=config["delta"],
                )
                naive = int(np.argmin(audit["scalar_paired"][:, :audit_size].mean(axis=1)))
                betting = None
                if audit_size == maximum_audit:
                    betting = anytime_betting_audit(
                        audit["scalar_paired"],
                        audit["scalar_lower"],
                        audit["scalar_upper"],
                        delta=config["delta"],
                    )
                budget_results = None
                if audit_size == maximum_audit and block_length == 5:
                    budget_results = {}
                    value_bound = float(np.sqrt(audit["scalar_target_upper"]))
                    for deployment_budget in config["flagship_deployment_budgets"]:
                        budget = budget_aware_variance_audit(
                            audit["scalar_candidate_second"][1:, :audit_size],
                            audit["scalar_target_second"][:audit_size],
                            audit["values"][:audit_size],
                            (
                                np.zeros(len(interpolations) - 1),
                                audit["scalar_candidate_upper"][1:],
                            ),
                            (0.0, audit["scalar_target_upper"]),
                            (0.0, value_bound),
                            audit_budget=audit_size,
                            deployment_budget=deployment_budget,
                            delta=config["delta"],
                        )
                        selected_index = (
                            budget.selected_index + 1
                            if budget.selected_index is not None
                            else None
                        )
                        budget_results[str(deployment_budget)] = {
                            "strictly_certified": budget.strictly_certified,
                            "selected_index": selected_index,
                            "selected_scalar_variance_ratio": float(
                                scalar_ratios[selected_index]
                                if selected_index is not None
                                else 1.0
                            ),
                            "minimum_upper_total_variance_difference": float(
                                np.min(budget.upper_total_variance_differences)
                            ),
                            "common_mean_interval": list(budget.common_mean_interval),
                        }
                record = {
                        "proposal_seed": proposal_seed,
                        "block_length": block_length,
                        "audit_sample_size": audit_size,
                        "scalar_selected_index": scalar_cert.selected_index,
                        "scalar_strictly_certified": scalar_cert.strictly_certified,
                        "scalar_selected_variance_ratio": float(
                            scalar_ratios[scalar_cert.selected_index]
                            if scalar_cert.strictly_certified else 1.0
                        ),
                        "gradient_selected_index": gradient_cert.selected_index,
                        "gradient_strictly_certified": gradient_cert.strictly_certified,
                        "gradient_selected_trace_ratio": float(
                            gradient_ratios[gradient_cert.selected_index]
                            if gradient_cert.strictly_certified else 1.0
                        ),
                        "raw_scalar_variance_ratio": float(scalar_ratios[-1]),
                        "raw_gradient_trace_ratio": float(gradient_ratios[-1]),
                        "defensive_scalar_variance_ratio": float(
                            scalar_ratios[int(np.argmin(np.abs(interpolations - 0.2)))]
                        ),
                        "naive_scalar_variance_ratio": float(scalar_ratios[naive]),
                        "naive_harmful": bool(scalar_ratios[naive] > 1.0),
                        "paired_hoeffding_strict": hoeffding.strictly_certified,
                        "separate_second_moment_strict": separate.strictly_certified,
                        "betting_strict": betting.strictly_certified if betting else None,
                        "betting_stopping_sample_size": betting.stopping_sample_size if betting else None,
                        "scalar_budget_aware": budget_results,
                        "heldout_scalar_mean": scalar_mean,
                    }
                records.append(record)
                block_records.append(record)
                if audit_size == maximum_audit:
                    final_scalar_cert = scalar_cert
                    final_gradient_cert = gradient_cert

            for objective, coefficients, certificate in (
                ("scalar", moment_coefficients, final_scalar_cert),
                ("gradient", gradient_moment_coefficients, final_gradient_cert),
            ):
                selected_index = (
                    certificate.selected_index if certificate.strictly_certified else 0
                )

                def selected_policy(stage, current_states, index=selected_index, model=coefficients):
                    return candidate_family(
                        stage,
                        current_states,
                        model,
                        config["ratio_cap"],
                        interpolations,
                    )[0][index]

                deployment_states, deployment_actions, deployment_rewards, deployment_mu = rollout(
                    config["direct_deployment_trajectories"],
                    block_length,
                    rng,
                    config,
                    selected_policy,
                )
                deployment_values = target_values(
                    deployment_states, deployment_rewards, bootstrap_coefficients, config
                )
                target_likelihood = np.ones(len(deployment_values))
                candidate_likelihood = np.ones(len(deployment_values))
                for stage in range(block_length):
                    target = target_probabilities(deployment_states[:, stage])
                    row = np.arange(len(deployment_values))
                    target_likelihood *= target[row, deployment_actions[:, stage]]
                    candidate_likelihood *= deployment_mu[:, stage]
                weights = target_likelihood / candidate_likelihood
                maximum_record = block_records[-1]
                if objective == "scalar":
                    maximum_record["direct_scalar_variance_ratio"] = float(
                        np.var(weights * deployment_values, ddof=1) / scalar_baseline_variance
                    )
                else:
                    deployment_gradient = score_vectors(
                        deployment_states, deployment_actions, deployment_values
                    ) * weights[:, None]
                    direct_trace = float(
                        np.mean(np.sum(deployment_gradient**2, axis=1))
                        - np.sum(deployment_gradient.mean(axis=0) ** 2)
                    )
                    maximum_record["direct_gradient_trace_ratio"] = (
                        direct_trace / gradient_baseline_risk
                    )

            if block_length == 5:
                for cap in config["ratio_cap_sensitivity"]:
                    cap_audit = paired_objects(
                        audit_states,
                        audit_actions,
                        audit_rewards,
                        bootstrap_coefficients,
                        moment_coefficients,
                        cap,
                        interpolations,
                        config,
                    )
                    cap_cert = finite_family_paired_audit(
                        cap_audit["scalar_paired"],
                        cap_audit["scalar_lower"],
                        cap_audit["scalar_upper"],
                        delta=config["delta"],
                    )
                    sensitivity.append(
                        {
                            "proposal_seed": proposal_seed,
                            "kind": "ratio_cap",
                            "value": cap,
                            "strict": cap_cert.strictly_certified,
                        }
                    )
                for training_size in config["training_size_sensitivity"]:
                    sensitivity_rng = np.random.default_rng(seed + training_size)
                    sensitivity_bootstrap, sensitivity_moment, _ = fit_design(
                        train_states[:training_size],
                        train_actions[:training_size],
                        train_rewards[:training_size],
                        sensitivity_rng,
                        config,
                    )
                    training_audit = paired_objects(
                        audit_states,
                        audit_actions,
                        audit_rewards,
                        sensitivity_bootstrap,
                        sensitivity_moment,
                        config["ratio_cap"],
                        interpolations,
                        config,
                    )
                    training_cert = finite_family_paired_audit(
                        training_audit["scalar_paired"],
                        training_audit["scalar_lower"],
                        training_audit["scalar_upper"],
                        delta=config["delta"],
                    )
                    sensitivity.append(
                        {
                            "proposal_seed": proposal_seed,
                            "kind": "training_trajectories",
                            "value": training_size,
                            "strict": training_cert.strictly_certified,
                        }
                    )
                if proposal_seed < config["audit_logger_sensitivity_seeds"]:
                    uniform_policy = lambda stage, current_states: np.full(
                        (len(current_states), 2), 0.5
                    )
                    uniform_states, uniform_actions, uniform_rewards, uniform_probability = rollout(
                        maximum_audit,
                        block_length,
                        rng,
                        config,
                        uniform_policy,
                    )
                    uniform_audit = paired_objects(
                        uniform_states,
                        uniform_actions,
                        uniform_rewards,
                        bootstrap_coefficients,
                        moment_coefficients,
                        config["ratio_cap"],
                        interpolations,
                        config,
                        audit_probabilities=uniform_probability,
                    )
                    _, ratio_lower, ratio_upper = candidate_family(
                        0,
                        uniform_states[:, 0],
                        moment_coefficients,
                        config["ratio_cap"],
                        interpolations,
                    )
                    value_bound = config["reward_total_bound"] * sum(
                        config["gamma"] ** stage / block_length
                        for stage in range(block_length)
                    ) + config["gamma"] ** block_length * config["bootstrap_bound"]
                    target_to_uniform_upper = 1.8
                    uniform_lower = np.full(
                        len(interpolations),
                        -(target_to_uniform_upper**block_length) * value_bound**2,
                    )
                    uniform_upper = (
                        (target_to_uniform_upper * ratio_upper) ** block_length
                        * (1.0 / ratio_lower) ** (2 * block_length)
                        * value_bound**2
                    )
                    uniform_lower[0] = uniform_upper[0] = 0.0
                    uniform_cert = finite_family_paired_audit(
                        uniform_audit["scalar_paired"],
                        uniform_lower,
                        uniform_upper,
                        delta=config["delta"],
                    )
                    sensitivity.append(
                        {
                            "proposal_seed": proposal_seed,
                            "kind": "audit_logger",
                            "value": "uniform",
                            "strict": uniform_cert.strictly_certified,
                        }
                    )
                    sensitivity.append(
                        {
                            "proposal_seed": proposal_seed,
                            "kind": "audit_logger",
                            "value": "target",
                            "strict": final_scalar_cert.strictly_certified,
                        }
                    )
                for indices in ([0, 7], [0, 3, 5, 7], list(range(8))):
                    subset = np.asarray(indices, dtype=int)
                    family_cert = finite_family_paired_audit(
                        audit["scalar_paired"][subset],
                        audit["scalar_lower"][subset],
                        audit["scalar_upper"][subset],
                        delta=config["delta"],
                    )
                    sensitivity.append(
                        {
                            "proposal_seed": proposal_seed,
                            "kind": "candidate_family_size",
                            "value": len(indices),
                            "strict": family_cert.strictly_certified,
                        }
                    )
            print(
                json.dumps(
                    {"progress": {"proposal_seed": proposal_seed + 1, "block_length": block_length}}
                ),
                flush=True,
            )

    summary = []
    for block_length in config["block_lengths"]:
        for audit_size in config["audit_sample_sizes"]:
            rows = [
                row for row in records
                if row["block_length"] == block_length and row["audit_sample_size"] == audit_size
            ]
            scalar_strict = sum(row["scalar_strictly_certified"] for row in rows)
            gradient_strict = sum(row["gradient_strictly_certified"] for row in rows)
            scalar_ratios = [row["scalar_selected_variance_ratio"] for row in rows]
            conditional = [
                row["scalar_selected_variance_ratio"]
                for row in rows if row["scalar_strictly_certified"]
            ]
            improved = sum(ratio < 1.0 for ratio in scalar_ratios)
            summary.append(
                {
                    "block_length": block_length,
                    "audit_sample_size": audit_size,
                    "independently_trained_proposals": len(rows),
                    "scalar_strict_count": scalar_strict,
                    "scalar_strict_rate_95_clopper_pearson": interval_rate(scalar_strict, len(rows)),
                    "gradient_strict_count": gradient_strict,
                    "gradient_strict_rate_95_clopper_pearson": interval_rate(gradient_strict, len(rows)),
                    "scalar_unconditional_ratio": distribution_summary(scalar_ratios),
                    "scalar_conditional_ratio_among_strict": (
                        distribution_summary(conditional) if conditional else None
                    ),
                    "gradient_unconditional_ratio": distribution_summary(
                        [row["gradient_selected_trace_ratio"] for row in rows]
                    ),
                    "direct_scalar_variance_ratio": (
                        distribution_summary([row["direct_scalar_variance_ratio"] for row in rows])
                        if audit_size == maximum_audit else None
                    ),
                    "direct_gradient_trace_ratio": (
                        distribution_summary([row["direct_gradient_trace_ratio"] for row in rows])
                        if audit_size == maximum_audit else None
                    ),
                    "raw_scalar_ratio": distribution_summary(
                        [row["raw_scalar_variance_ratio"] for row in rows]
                    ),
                    "defensive_scalar_ratio": distribution_summary(
                        [row["defensive_scalar_variance_ratio"] for row in rows]
                    ),
                    "paired_hoeffding_strict_count": sum(row["paired_hoeffding_strict"] for row in rows),
                    "separate_second_moment_strict_count": sum(
                        row["separate_second_moment_strict"] for row in rows
                    ),
                    "naive_harmful_count": sum(row["naive_harmful"] for row in rows),
                    "one_sided_exact_sign_p_value": float(
                        binomtest(improved, len(rows), 0.5, alternative="greater").pvalue
                    ),
                }
            )

    sensitivity_summary = []
    for kind in {row["kind"] for row in sensitivity}:
        for value in sorted(
            {row["value"] for row in sensitivity if row["kind"] == kind}, key=str
        ):
            rows = [row for row in sensitivity if row["kind"] == kind and row["value"] == value]
            sensitivity_summary.append(
                {"kind": kind, "value": value, "strict_rate": float(np.mean([row["strict"] for row in rows]))}
            )

    flagship_budget_aware_summary = []
    flagship_rows = [
        row
        for row in records
        if row["block_length"] == 5 and row["audit_sample_size"] == maximum_audit
    ]
    for deployment_budget in config["flagship_deployment_budgets"]:
        outcomes = [
            row["scalar_budget_aware"][str(deployment_budget)]
            for row in flagship_rows
        ]
        flagship_budget_aware_summary.append(
            {
                "block_length": 5,
                "audit_sample_size": maximum_audit,
                "deployment_budget": deployment_budget,
                "independently_trained_proposals": len(outcomes),
                "strict_count": sum(item["strictly_certified"] for item in outcomes),
                "strict_rate": float(
                    np.mean([item["strictly_certified"] for item in outcomes])
                ),
                "unconditional_selected_scalar_ratio": distribution_summary(
                    [item["selected_scalar_variance_ratio"] for item in outcomes]
                ),
            }
        )

    output = {
        "config": config,
        "benchmark": (
            "vectorized Gymnasium-equation CartPole with declared Gaussian dynamics noise "
            "and Bernoulli rewards; intended actions change every within-block state law"
        ),
        "estimand": (
            "unclipped bounded K-step reward plus independently learned polynomial bootstrap; "
            "scalar value variance and trace covariance of a three-dimensional REINFORCE estimator"
        ),
        "primary_outcome": config["primary_outcome"],
        "residual_bound_sensitivity": "not applicable: the flagship target is bounded and never residual-clipped",
        "summary": summary,
        "flagship_budget_aware_summary": flagship_budget_aware_summary,
        "sensitivity": sensitivity_summary,
        "records": records,
    }
    Path(args.output).write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "summary": summary,
                "flagship_budget_aware_summary": flagship_budget_aware_summary,
                "sensitivity": sensitivity_summary,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
