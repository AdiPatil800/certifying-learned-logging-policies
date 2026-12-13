#!/usr/bin/env python3
"""Re-audit a nominally learned residual proposal under CartPole shifts."""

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
    cartpole_stable,
    independent_actor_states,
    policy_probabilities,
    q_bootstrap,
)
from scripts.run_robust_bpo_official_cartpole_residual import (
    batched_policy,
    candidate_design,
    learn_residual_design,
    sample_sd,
)
from src.robust_bpo import direct_contextual_residual_audit


def shifted_cartpole_next(states, actions, dynamics):
    states = np.asarray(states, dtype=float)
    actions = np.asarray(actions, dtype=int)
    x, x_dot, theta, theta_dot = states.T
    gravity = dynamics["gravity"]
    length = dynamics["pole_length"]
    pole_mass = dynamics["pole_mass"]
    total_mass = pole_mass + dynamics["cart_mass"]
    polemass_length = pole_mass * length
    force = np.where(actions == 1, dynamics["force"], -dynamics["force"])
    costheta = np.cos(theta)
    sintheta = np.sin(theta)
    temp = (force + polemass_length * theta_dot**2 * sintheta) / total_mass
    thetaacc = (gravity * sintheta - costheta * temp) / (
        length * (4.0 / 3.0 - pole_mass * costheta**2 / total_mass)
    )
    xacc = temp - polemass_length * thetaacc * costheta / total_mass
    return np.column_stack(
        [
            x + 0.02 * x_dot,
            x_dot + 0.02 * xacc,
            theta + 0.02 * theta_dot,
            theta_dot + 0.02 * thetaacc,
        ]
    )


def independent_shift_states(
    model, sample_count, time_limit, seed, dynamics, initial_halfwidths
):
    """Draw iid random-time states under the declared shifted dynamics."""

    rng = np.random.default_rng(seed)
    halfwidths = np.asarray(initial_halfwidths, dtype=float)
    accepted = []
    attempts = 0
    while sum(len(batch) for batch in accepted) < sample_count:
        batch_size = min(20000, max(2048, sample_count))
        state = rng.uniform(-halfwidths, halfwidths, size=(batch_size, 4))
        burnin = rng.integers(0, time_limit, size=batch_size)
        alive = np.ones(batch_size, dtype=bool)
        captured = np.zeros(batch_size, dtype=bool)
        sampled_state = np.empty_like(state)
        attempts += batch_size
        for stage in range(time_limit):
            take = alive & (burnin == stage)
            if np.any(take):
                sampled_state[take] = state[take]
                captured[take] = True
            advance = alive & (burnin > stage)
            if not np.any(advance):
                continue
            probabilities = policy_probabilities(model, state[advance])[0]
            actions = (
                rng.random(np.sum(advance)) > probabilities[:, 0]
            ).astype(int)
            state[advance] = shifted_cartpole_next(
                state[advance], actions, dynamics
            )
            alive[advance] = cartpole_stable(state[advance])
        accepted.append(sampled_state[captured])
    return np.concatenate(accepted, axis=0)[:sample_count].astype(np.float32), attempts


def shifted_targets(model, states, actions, dynamics, bootstrap_cap, batch_size=2048):
    outputs = []
    for start in range(0, len(states), batch_size):
        batch_states = states[start : start + batch_size]
        batch_actions = actions[start : start + batch_size]
        next_states = shifted_cartpole_next(batch_states, batch_actions, dynamics)
        done = ~cartpole_stable(next_states)
        bootstrap = np.clip(q_bootstrap(model, next_states), 0.0, bootstrap_cap)
        outputs.append(1.0 + model.gamma * (~done) * bootstrap)
    return np.concatenate(outputs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/robust_bpo_cartpole_shift.json")
    parser.add_argument("--output", default="results/robust_bpo_cartpole_shift.json")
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
    design_seconds = 0.0
    shift_seconds = {name: 0.0 for name in config["dynamics"]}
    for replicate in range(config["replicates"]):
        seed = config["seed"] + 10000 * replicate
        design_start = time.perf_counter()
        training_states, training_attempts = independent_actor_states(
            model,
            config["training_states"],
            config["state_time_limit"],
            seed + 1,
        )
        baseline_model, moment_model = learn_residual_design(
            model, training_states, config, rng
        )
        design_seconds += time.perf_counter() - design_start

        for shift_index, (shift, dynamics) in enumerate(config["dynamics"].items()):
            shift_start = time.perf_counter()
            shift_seed = seed + 100 * (shift_index + 1)
            audit_states, audit_attempts = independent_shift_states(
                model,
                maximum_audit,
                config["state_time_limit"],
                shift_seed + 2,
                dynamics,
                config["initial_halfwidths"],
            )
            pi, baseline, family, ratio_lower, ratio_upper = candidate_design(
                model,
                audit_states,
                baseline_model,
                moment_model,
                config,
            )
            actions = np.asarray([rng.choice(2, p=row) for row in pi])
            raw_targets = shifted_targets(
                model,
                audit_states,
                actions,
                dynamics,
                config["bootstrap_cap"],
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
                row = {
                    "replicate": replicate,
                    "shift": shift,
                    "audit_size": audit_size,
                    "selected_index": audit.selected_index,
                    "selected_interpolation": config["candidate_interpolations"][
                        audit.selected_index
                    ],
                    "strictly_certified": audit.strictly_certified,
                    "lower": audit.lower.tolist(),
                    "upper": audit.upper.tolist(),
                    "training_state_attempts": training_attempts,
                    "audit_state_attempts": audit_attempts,
                }
                records.append(row)
                replicate_rows.append(row)

            evaluation_states, evaluation_attempts = independent_shift_states(
                model,
                config["evaluation_states"],
                config["state_time_limit"],
                shift_seed + 3,
                dynamics,
                config["initial_halfwidths"],
            )
            eval_pi, eval_baseline, eval_family, _, _ = candidate_design(
                model,
                evaluation_states,
                baseline_model,
                moment_model,
                config,
            )
            action_targets = np.stack(
                [
                    shifted_targets(
                        model,
                        evaluation_states,
                        np.full(config["evaluation_states"], action),
                        dynamics,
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
                estimator = eval_baseline[:, None] + eval_pi / candidate * residual
                second = float(
                    np.mean(np.sum(candidate * estimator**2, axis=1))
                )
                variance_ratios.append((second - target_mean**2) / baseline_variance)
            for row in replicate_rows:
                row.update(
                    {
                        "evaluation_variance_ratio": float(
                            variance_ratios[row["selected_index"]]
                        ),
                        "plugin_evaluation_variance_ratio": float(
                            variance_ratios[-1]
                        ),
                        "evaluation_clip_rate": float(
                            np.mean(np.abs(raw_residual) > config["residual_bound"])
                        ),
                        "evaluation_state_attempts": evaluation_attempts,
                    }
                )
            shift_seconds[shift] += time.perf_counter() - shift_start
            print(
                json.dumps(
                    {
                        "progress": {
                            "replicate": replicate + 1,
                            "replicates": config["replicates"],
                            "shift": shift,
                            "strict_at_maximum_audit": replicate_rows[-1][
                                "strictly_certified"
                            ],
                            "evaluation_ratio_at_maximum_audit": replicate_rows[-1][
                                "evaluation_variance_ratio"
                            ],
                        }
                    }
                ),
                flush=True,
            )

    summary = {}
    for shift in config["dynamics"]:
        summary[shift] = {}
        for audit_size in config["audit_sizes"]:
            selected = [
                row
                for row in records
                if row["shift"] == shift and row["audit_size"] == audit_size
            ]
            ratios = [row["evaluation_variance_ratio"] for row in selected]
            summary[shift][str(audit_size)] = {
                "strict_rate": float(
                    np.mean([row["strictly_certified"] for row in selected])
                ),
                "mean_selected_interpolation": float(
                    np.mean([row["selected_interpolation"] for row in selected])
                ),
                "mean_evaluation_variance_ratio": float(np.mean(ratios)),
                "evaluation_variance_ratio_sd": sample_sd(ratios),
                "mean_plugin_evaluation_variance_ratio": float(
                    np.mean(
                        [row["plugin_evaluation_variance_ratio"] for row in selected]
                    )
                ),
                "mean_clip_rate": float(
                    np.mean([row["evaluation_clip_rate"] for row in selected])
                ),
            }
    output = {
        "config": config,
        "upstream_commit": "e20ea9bf31aea0b67230fcbee387f1b9d8fa2034",
        "training_law": "nominal actor random-time states",
        "shift_protocol": "freeze nominal polynomial design; collect fresh audit and evaluation states under each declared dynamics law",
        "summary": summary,
        "runtime_seconds": {
            "actor_training": actor_seconds,
            "nominal_design_total": design_seconds,
            "shift_audit_evaluation_total": shift_seconds,
            "total": time.perf_counter() - start,
        },
        "records": records,
    }
    Path(args.output).write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"summary": summary, "runtime_seconds": output["runtime_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
