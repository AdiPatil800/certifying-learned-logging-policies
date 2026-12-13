#!/usr/bin/env python3
"""Measure downstream value-regression noise after a certified CartPole audit."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import time
from pathlib import Path

import numpy as np

from scripts.run_robust_bpo_official_cartpole_audit import (
    build_model,
    independent_actor_states,
)
from scripts.run_robust_bpo_official_cartpole_residual import (
    batched_targets,
    candidate_design,
    learn_residual_design,
    polynomial_features,
)
from src.robust_bpo import (
    direct_contextual_residual_audit,
    ridge_prediction_noise_variance,
)


def sample_binary(probabilities: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Inverse-CDF samples for a two-action policy without row-sum sensitivity."""

    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] != 2:
        raise ValueError("binary probabilities must have shape [N,2]")
    return (rng.random(len(probabilities)) > probabilities[:, 0]).astype(int)


def clipped_action_targets(model, states, baseline, config):
    raw = np.stack(
        [
            batched_targets(
                model,
                states,
                np.full(len(states), action),
                config["bootstrap_cap"],
            )
            for action in range(2)
        ],
        axis=1,
    )
    return baseline[:, None] + np.clip(
        raw - baseline[:, None],
        -config["residual_bound"],
        config["residual_bound"],
    )


def sample_sd(values):
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/robust_bpo_cartpole_value_learning.json"
    )
    parser.add_argument(
        "--output", default="results/robust_bpo_cartpole_value_learning.json"
    )
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    start = time.perf_counter()
    model, _, _ = build_model(config["actor_seed"])
    with contextlib.redirect_stderr(io.StringIO()):
        model.train(
            config["checkpoint_steps"],
            num_eval_episodes=0,
            eval_freq=0,
            log_freq=0,
            stats_window_size=32,
        )

    maximum_regression = max(config["regression_sizes"])
    records = []
    for replicate in range(config["replicates"]):
        seed = config["seed"] + 10000 * replicate
        rng = np.random.default_rng(seed)
        design_states, design_attempts = independent_actor_states(
            model, config["training_states"], config["state_time_limit"], seed + 1
        )
        baseline_model, moment_model = learn_residual_design(
            model, design_states, config, rng
        )

        audit_states, audit_attempts = independent_actor_states(
            model, config["audit_size"], config["state_time_limit"], seed + 2
        )
        audit_pi, audit_baseline, audit_family, lower, upper = candidate_design(
            model, audit_states, baseline_model, moment_model, config
        )
        audit_actions = sample_binary(audit_pi, rng)
        raw_audit_targets = batched_targets(
            model, audit_states, audit_actions, config["bootstrap_cap"]
        )
        audit_targets = audit_baseline + np.clip(
            raw_audit_targets - audit_baseline,
            -config["residual_bound"],
            config["residual_bound"],
        )
        rows = np.arange(config["audit_size"])
        audit = direct_contextual_residual_audit(
            audit_pi[rows, audit_actions],
            audit_family[:, rows, audit_actions],
            audit_targets,
            audit_baseline,
            lower,
            upper,
            residual_bound=config["residual_bound"],
            delta=config["delta"],
        )

        regression_states, regression_attempts = independent_actor_states(
            model, maximum_regression, config["state_time_limit"], seed + 3
        )
        evaluation_states, evaluation_attempts = independent_actor_states(
            model, config["evaluation_states"], config["state_time_limit"], seed + 4
        )
        reg_pi, reg_baseline, reg_family, _, _ = candidate_design(
            model, regression_states, baseline_model, moment_model, config
        )
        train_features_full = polynomial_features(regression_states)
        evaluation_features = polynomial_features(evaluation_states)
        targets_full = clipped_action_targets(
            model, regression_states, reg_baseline, config
        )
        selected_full = reg_family[audit.selected_index]

        for regression_size in config["regression_sizes"]:
            features = train_features_full[:regression_size]
            pi = reg_pi[:regression_size]
            baseline = reg_baseline[:regression_size]
            targets = targets_full[:regression_size]
            selected = selected_full[:regression_size]
            residual = targets - baseline[:, None]
            conditional_mean = np.sum(pi * targets, axis=1)
            selected_outcomes = baseline[:, None] + pi / selected * residual
            on_policy_variance = np.maximum(
                0.0,
                np.sum(pi * targets**2, axis=1) - conditional_mean**2,
            )
            selected_variance = np.maximum(
                0.0,
                np.sum(selected * selected_outcomes**2, axis=1)
                - conditional_mean**2,
            )
            on_policy_prediction_variance = ridge_prediction_noise_variance(
                features,
                evaluation_features,
                on_policy_variance,
                ridge_penalty=config["ridge_penalty"],
            )
            selected_prediction_variance = ridge_prediction_noise_variance(
                features,
                evaluation_features,
                selected_variance,
                ridge_penalty=config["ridge_penalty"],
            )

            gram = features.T @ features + config["ridge_penalty"] * np.eye(
                features.shape[1]
            )
            mean_coefficients = np.linalg.solve(
                gram, features.T @ conditional_mean
            )
            mean_prediction = evaluation_features @ mean_coefficients
            on_policy_errors = []
            selected_errors = []
            train_rows = np.arange(regression_size)
            for _ in range(config["monte_carlo_trials"]):
                uniforms = rng.random(regression_size)
                on_policy_actions = (uniforms > pi[:, 0]).astype(int)
                selected_actions = (uniforms > selected[:, 0]).astype(int)
                on_policy_labels = targets[train_rows, on_policy_actions]
                selected_labels = selected_outcomes[train_rows, selected_actions]
                on_policy_coefficients = np.linalg.solve(
                    gram, features.T @ on_policy_labels
                )
                selected_coefficients = np.linalg.solve(
                    gram, features.T @ selected_labels
                )
                on_policy_errors.append(
                    np.mean(
                        (evaluation_features @ on_policy_coefficients - mean_prediction)
                        ** 2
                    )
                )
                selected_errors.append(
                    np.mean(
                        (evaluation_features @ selected_coefficients - mean_prediction)
                        ** 2
                    )
                )

            records.append(
                {
                    "replicate": replicate,
                    "regression_size": regression_size,
                    "strictly_certified": audit.strictly_certified,
                    "selected_index": audit.selected_index,
                    "selected_interpolation": config["candidate_interpolations"][
                        audit.selected_index
                    ],
                    "selected_audit_upper": float(audit.upper[audit.selected_index]),
                    "mean_conditional_action_variance_ratio": float(
                        np.mean(selected_variance) / np.mean(on_policy_variance)
                    ),
                    "exact_prediction_noise_variance_ratio": float(
                        selected_prediction_variance / on_policy_prediction_variance
                    ),
                    "on_policy_prediction_noise_variance": on_policy_prediction_variance,
                    "selected_prediction_noise_variance": selected_prediction_variance,
                    "monte_carlo_prediction_mse_ratio": float(
                        np.mean(selected_errors) / np.mean(on_policy_errors)
                    ),
                    "monte_carlo_on_policy_mse": float(np.mean(on_policy_errors)),
                    "monte_carlo_selected_mse": float(np.mean(selected_errors)),
                    "design_state_attempts": design_attempts,
                    "audit_state_attempts": audit_attempts,
                    "regression_state_attempts": regression_attempts,
                    "evaluation_state_attempts": evaluation_attempts,
                }
            )
        print(
            f"completed replicate {replicate + 1}/{config['replicates']}",
            flush=True,
        )

    summary = {}
    for regression_size in config["regression_sizes"]:
        selected_rows = [
            row for row in records if row["regression_size"] == regression_size
        ]
        exact = [row["exact_prediction_noise_variance_ratio"] for row in selected_rows]
        monte_carlo = [row["monte_carlo_prediction_mse_ratio"] for row in selected_rows]
        summary[str(regression_size)] = {
            "strict_rate": float(
                np.mean([row["strictly_certified"] for row in selected_rows])
            ),
            "mean_exact_prediction_noise_variance_ratio": float(np.mean(exact)),
            "exact_prediction_noise_variance_ratio_sd": sample_sd(exact),
            "mean_monte_carlo_prediction_mse_ratio": float(np.mean(monte_carlo)),
            "monte_carlo_prediction_mse_ratio_sd": sample_sd(monte_carlo),
            "mean_conditional_action_variance_ratio": float(
                np.mean(
                    [row["mean_conditional_action_variance_ratio"] for row in selected_rows]
                )
            ),
        }

    output = {
        "config": config,
        "upstream_commit": "e20ea9bf31aea0b67230fcbee387f1b9d8fa2034",
        "target": "residual-clipped frozen one-step FQE value target",
        "primary_metric": (
            "exact fixed-design ridge prediction variance induced by action-label noise; "
            "state-design randomness and approximation error are excluded"
        ),
        "selection_information": (
            "all-action targets and prediction diagnostics are accessed only after the "
            "independent 30,000-state audit"
        ),
        "records": records,
        "summary": summary,
        "runtime_seconds": time.perf_counter() - start,
    }
    Path(args.output).write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
