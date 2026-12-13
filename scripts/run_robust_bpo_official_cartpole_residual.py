#!/usr/bin/env python3
"""Residualized continuous-state audit around the frozen official BPO actor."""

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
    cartpole_next,
    cartpole_stable,
    independent_actor_states,
    policy_probabilities,
    q_bootstrap,
)
from src.robust_bpo import (
    direct_contextual_block1_audit,
    direct_contextual_residual_audit,
    ratio_banded_behavior_family,
)


def polynomial_features(states):
    states = np.asarray(states, dtype=float)
    scale = np.asarray([2.4, 2.5, 0.2095, 3.0])
    normalized = states / scale
    columns = [np.ones(len(states)), normalized]
    columns.extend(normalized[:, index] ** 2 for index in range(4))
    columns.extend(
        normalized[:, first] * normalized[:, second]
        for first in range(4)
        for second in range(first + 1, 4)
    )
    return np.column_stack(columns)


def batched_policy(model, states, batch_size=2048):
    probabilities = np.concatenate(
        [
            policy_probabilities(model, states[start : start + batch_size])[0]
            for start in range(0, len(states), batch_size)
        ]
    )
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities


def batched_targets(model, states, actions, bootstrap_cap, batch_size=2048):
    outputs = []
    for start in range(0, len(states), batch_size):
        batch_states = states[start : start + batch_size]
        batch_actions = actions[start : start + batch_size]
        next_states = cartpole_next(batch_states, batch_actions)
        done = ~cartpole_stable(next_states)
        bootstrap = np.clip(q_bootstrap(model, next_states), 0.0, bootstrap_cap)
        outputs.append(1.0 + model.gamma * (~done) * bootstrap)
    return np.concatenate(outputs)


def ridge(features, targets, penalty):
    gram = features.T @ features + penalty * np.eye(features.shape[1])
    return np.linalg.solve(gram, features.T @ targets)


def sample_sd(values):
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def learn_residual_design(model, states, config, rng):
    probabilities = batched_policy(model, states)
    actions = np.asarray([rng.choice(2, p=row) for row in probabilities])
    targets = batched_targets(
        model, states, actions, config["bootstrap_cap"]
    )
    features = polynomial_features(states)
    baseline_coefficients = ridge(
        features, targets, config["ridge_penalty"]
    )
    target_upper = 1.0 + model.gamma * config["bootstrap_cap"]
    baseline = np.clip(features @ baseline_coefficients, 0.0, target_upper)
    residual = np.clip(
        targets - baseline,
        -config["residual_bound"],
        config["residual_bound"],
    )
    moment_coefficients = []
    for action in range(2):
        selected = actions == action
        moment_coefficients.append(
            ridge(
                features[selected],
                residual[selected] ** 2,
                config["ridge_penalty"],
            )
        )
    return baseline_coefficients, np.asarray(moment_coefficients)


def candidate_design(model, states, baseline_coefficients, moment_coefficients, config):
    probabilities = batched_policy(model, states)
    features = polynomial_features(states)
    target_upper = 1.0 + model.gamma * config["bootstrap_cap"]
    baseline = np.clip(features @ baseline_coefficients, 0.0, target_upper)
    moments = np.maximum(features @ moment_coefficients.T, 1e-8)
    proposal = probabilities * np.sqrt(moments)
    proposal /= proposal.sum(axis=1, keepdims=True)
    family, ratio_lower, ratio_upper = ratio_banded_behavior_family(
        probabilities,
        proposal,
        config["candidate_interpolations"],
        ratio_cap=config["ratio_cap"],
    )
    return probabilities, baseline, family, ratio_lower, ratio_upper


def main(
    learn_design=learn_residual_design,
    build_candidates=candidate_design,
    default_config="configs/robust_bpo_official_cartpole_residual.json",
    default_output="results/robust_bpo_official_cartpole_residual.json",
):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=default_config)
    parser.add_argument("--output", default=default_output)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    start = time.perf_counter()
    model, _, _ = build_model(config["actor_seed"])
    actor_start = time.perf_counter()
    with contextlib.redirect_stderr(io.StringIO()):
        model.train(
            config["checkpoint_steps"],
            num_eval_episodes=0,
            eval_freq=0,
            log_freq=0,
            stats_window_size=32,
        )
    actor_seconds = time.perf_counter() - actor_start

    maximum_audit = max(config["audit_sizes"])
    records = []
    rng = np.random.default_rng(config["seed"])
    for replicate in range(config["replicates"]):
        seed = config["seed"] + 10000 * replicate
        training_states, training_attempts = independent_actor_states(
            model,
            config["training_states"],
            config["state_time_limit"],
            seed + 1,
        )
        baseline_model, moment_model = learn_design(
            model, training_states, config, rng
        )

        audit_states, audit_attempts = independent_actor_states(
            model, maximum_audit, config["state_time_limit"], seed + 2
        )
        pi, baseline, family, ratio_lower, ratio_upper = build_candidates(
            model,
            audit_states,
            baseline_model,
            moment_model,
            config,
        )
        actions = np.asarray([rng.choice(2, p=row) for row in pi])
        raw_targets = batched_targets(
            model, audit_states, actions, config["bootstrap_cap"]
        )
        clipped_targets = baseline + np.clip(
            raw_targets - baseline,
            -config["residual_bound"],
            config["residual_bound"],
        )
        rows = np.arange(maximum_audit)
        pi_action = pi[rows, actions]
        candidate_action = family[:, rows, actions]
        replicate_rows = []
        for audit_size in config["audit_sizes"]:
            audit = direct_contextual_residual_audit(
                pi_action[:audit_size],
                candidate_action[:, :audit_size],
                clipped_targets[:audit_size],
                baseline[:audit_size],
                ratio_lower,
                ratio_upper,
                residual_bound=config["residual_bound"],
                delta=config["delta"],
            )
            uncentered = direct_contextual_block1_audit(
                pi_action[:audit_size],
                candidate_action[:, :audit_size],
                clipped_targets[:audit_size],
                ratio_lower,
                ratio_upper,
                target_bound=(
                    1.0
                    + model.gamma * config["bootstrap_cap"]
                    + config["residual_bound"]
                ),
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
                "uncentered_selected_index": uncentered.selected_index,
                "uncentered_selected_interpolation": config[
                    "candidate_interpolations"
                ][uncentered.selected_index],
                "uncentered_strictly_certified": uncentered.strictly_certified,
                "uncentered_upper": uncentered.upper.tolist(),
                "training_state_attempts": training_attempts,
                "audit_state_attempts": audit_attempts,
            }
            records.append(row)
            replicate_rows.append(row)

        evaluation_states, evaluation_attempts = independent_actor_states(
            model,
            config["evaluation_states"],
            config["state_time_limit"],
            seed + 3,
        )
        eval_pi, eval_baseline, eval_family, _, _ = build_candidates(
            model,
            evaluation_states,
            baseline_model,
            moment_model,
            config,
        )
        action_targets = np.stack(
            [
                batched_targets(
                    model,
                    evaluation_states,
                    np.full(config["evaluation_states"], action),
                    config["bootstrap_cap"],
                )
                for action in range(2)
            ],
            axis=1,
        )
        raw_residual = action_targets - eval_baseline[:, None]
        residual = np.clip(
            raw_residual,
            -config["residual_bound"],
            config["residual_bound"],
        )
        target_values = eval_baseline[:, None] + residual
        target_mean = float(np.mean(np.sum(eval_pi * target_values, axis=1)))
        baseline_second = float(
            np.mean(np.sum(eval_pi * target_values**2, axis=1))
        )
        baseline_variance = baseline_second - target_mean**2
        variance_ratios = []
        for candidate in eval_family:
            estimator = (
                eval_baseline[:, None] + eval_pi / candidate * residual
            )
            second = float(np.mean(np.sum(candidate * estimator**2, axis=1)))
            variance_ratios.append((second - target_mean**2) / baseline_variance)
        variance_ratios = np.asarray(variance_ratios)
        for row in replicate_rows:
            row["evaluation_variance_ratio"] = float(
                variance_ratios[row["selected_index"]]
            )
            row["plugin_evaluation_variance_ratio"] = float(variance_ratios[-1])

        final_row = replicate_rows[-1]
        deployment_states, deployment_attempts = independent_actor_states(
            model,
            config["deployment_states"],
            config["state_time_limit"],
            seed + 4,
        )
        dep_pi, dep_baseline, dep_family, _, _ = build_candidates(
            model,
            deployment_states,
            baseline_model,
            moment_model,
            config,
        )
        selected = dep_family[final_row["selected_index"]]
        selected = selected / selected.sum(axis=1, keepdims=True)
        deployment_actions = np.asarray(
            [rng.choice(2, p=row) for row in selected]
        )
        deployment_targets = batched_targets(
            model,
            deployment_states,
            deployment_actions,
            config["bootstrap_cap"],
        )
        deployment_residual = np.clip(
            deployment_targets - dep_baseline,
            -config["residual_bound"],
            config["residual_bound"],
        )
        dep_rows = np.arange(config["deployment_states"])
        weights = (
            dep_pi[dep_rows, deployment_actions]
            / selected[dep_rows, deployment_actions]
        )
        estimates = dep_baseline + weights * deployment_residual
        final_row.update(
            {
                "evaluation_state_attempts": evaluation_attempts,
                "evaluation_target_mean": target_mean,
                "evaluation_baseline_variance": baseline_variance,
                "evaluation_clip_rate": float(
                    np.mean(np.abs(raw_residual) > config["residual_bound"])
                ),
                "mean_proposal_total_variation": float(
                    np.mean(0.5 * np.sum(np.abs(eval_family[-1] - eval_pi), axis=1))
                ),
                "deployment_state_attempts": deployment_attempts,
                "deployment_variance_ratio": float(
                    np.var(estimates, ddof=1) / baseline_variance
                ),
                "deployment_bias": float(np.mean(estimates) - target_mean),
                "deployment_ess_fraction": float(
                    weights.sum() ** 2 / (len(weights) * np.sum(weights**2))
                ),
            }
        )
        print(
            json.dumps(
                {
                    "progress": {
                        "replicate": replicate + 1,
                        "replicates": config["replicates"],
                        "residual_strict_at_maximum_audit": final_row[
                            "strictly_certified"
                        ],
                        "uncentered_strict_at_maximum_audit": final_row[
                            "uncentered_strictly_certified"
                        ],
                    }
                }
            ),
            flush=True,
        )

    summary = {}
    for audit_size in config["audit_sizes"]:
        selected_rows = [row for row in records if row["audit_size"] == audit_size]
        ratios = [row["evaluation_variance_ratio"] for row in selected_rows]
        summary[str(audit_size)] = {
            "strict_rate": float(
                np.mean([row["strictly_certified"] for row in selected_rows])
            ),
            "mean_selected_interpolation": float(
                np.mean([row["selected_interpolation"] for row in selected_rows])
            ),
            "mean_evaluation_variance_ratio": float(np.mean(ratios)),
            "evaluation_variance_ratio_sd": sample_sd(ratios),
            "mean_plugin_evaluation_variance_ratio": float(
                np.mean(
                    [row["plugin_evaluation_variance_ratio"] for row in selected_rows]
                )
            ),
            "uncentered_strict_rate": float(
                np.mean(
                    [row["uncentered_strictly_certified"] for row in selected_rows]
                )
            ),
            "mean_uncentered_selected_interpolation": float(
                np.mean(
                    [
                        row["uncentered_selected_interpolation"]
                        for row in selected_rows
                    ]
                )
            ),
        }
    final_rows = [row for row in records if row["audit_size"] == maximum_audit]
    deployment_ratios = [row["deployment_variance_ratio"] for row in final_rows]
    output = {
        "config": config,
        "upstream_commit": "e20ea9bf31aea0b67230fcbee387f1b9d8fa2034",
        "target_actor": "official BPO actor at the declared early checkpoint",
        "estimand": config.get(
            "estimand",
            "variance of the residual-clipped one-step FQE target under a frozen polynomial baseline",
        ),
        "function_approximator": config.get(
            "function_approximator", "degree-two polynomial ridge regression"
        ),
        "state_law": "iid actor rollouts at a uniform time in [0,state_time_limit), conditioned on survival",
        "design_information": "independent target-law training states and sampled actions",
        "selection_information": "independent target-law audit states and sampled actions",
        "evaluation_information": "independent all-action scoring and direct selected-candidate deployment",
        "summary": summary,
        "deployment_summary": {
            "mean_variance_ratio": float(np.mean(deployment_ratios)),
            "variance_ratio_sd": sample_sd(deployment_ratios),
            "mean_absolute_bias": float(
                np.mean([abs(row["deployment_bias"]) for row in final_rows])
            ),
            "mean_ess_fraction": float(
                np.mean([row["deployment_ess_fraction"] for row in final_rows])
            ),
            "mean_evaluation_clip_rate": float(
                np.mean([row["evaluation_clip_rate"] for row in final_rows])
            ),
            "mean_proposal_total_variation": float(
                np.mean([row["mean_proposal_total_variation"] for row in final_rows])
            ),
        },
        "ablation": {
            "residual_audit_bound": config["residual_bound"],
            "uncentered_audit_absolute_bound": (
                1.0
                + model.gamma * config["bootstrap_cap"]
                + config["residual_bound"]
            ),
            "comparison": "same candidates and audit observations; only frozen-baseline residualization is removed",
        },
        "runtime_seconds": {
            "actor_training": actor_seconds,
            "total": time.perf_counter() - start,
        },
        "records": records,
    }
    Path(args.output).write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"summary": summary, "deployment": output["deployment_summary"]}, indent=2))


if __name__ == "__main__":
    main()
