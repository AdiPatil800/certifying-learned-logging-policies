#!/usr/bin/env python3
"""Residual audit across independently trained official BPO actors."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

from scripts.run_robust_bpo_official_cartpole_audit import build_model, independent_actor_states
from scripts.run_robust_bpo_official_cartpole_residual import (
    batched_targets,
    candidate_design,
    learn_residual_design,
)
from src.robust_bpo import direct_contextual_residual_audit


def rate_interval(successes: int, trials: int) -> list[float]:
    lower = 0.0 if successes == 0 else float(beta.ppf(0.025, successes, trials - successes + 1))
    upper = 1.0 if successes == trials else float(beta.ppf(0.975, successes + 1, trials - successes))
    return [lower, upper]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/robust_bpo_official_cartpole_multiactor_residual.json"
    )
    parser.add_argument(
        "--output", default="results/robust_bpo_official_cartpole_multiactor_residual.json"
    )
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    maximum_audit = max(config["audit_sizes"])
    records = []

    for actor_seed in config["actor_seeds"]:
        model, _, _ = build_model(actor_seed)
        with contextlib.redirect_stderr(io.StringIO()):
            model.train(
                config["checkpoint_steps"],
                num_eval_episodes=0,
                eval_freq=0,
                log_freq=0,
                stats_window_size=32,
            )
        rng = np.random.default_rng(config["seed"] + 100000 * actor_seed)
        training_states, _ = independent_actor_states(
            model,
            config["training_states"],
            config["state_time_limit"],
            config["seed"] + 100000 * actor_seed + 1,
        )
        baseline_model, moment_model = learn_residual_design(
            model, training_states, config, rng
        )
        audit_states, _ = independent_actor_states(
            model,
            maximum_audit,
            config["state_time_limit"],
            config["seed"] + 100000 * actor_seed + 2,
        )
        pi, baseline, family, ratio_lower, ratio_upper = candidate_design(
            model, audit_states, baseline_model, moment_model, config
        )
        actions = np.asarray([rng.choice(2, p=row) for row in pi])
        raw_target = batched_targets(model, audit_states, actions, config["bootstrap_cap"])
        clipped_target = baseline + np.clip(
            raw_target - baseline, -config["residual_bound"], config["residual_bound"]
        )
        rows = np.arange(maximum_audit)
        pi_action = pi[rows, actions]
        family_action = family[:, rows, actions]

        evaluation_states, _ = independent_actor_states(
            model,
            config["evaluation_states"],
            config["state_time_limit"],
            config["seed"] + 100000 * actor_seed + 3,
        )
        eval_pi, eval_baseline, eval_family, _, _ = candidate_design(
            model, evaluation_states, baseline_model, moment_model, config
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
        clipped_residual = np.clip(
            raw_residual, -config["residual_bound"], config["residual_bound"]
        )
        clipped_values = eval_baseline[:, None] + clipped_residual
        raw_mean = float(np.mean(np.sum(eval_pi * action_targets, axis=1)))
        clipped_mean = float(np.mean(np.sum(eval_pi * clipped_values, axis=1)))
        clipped_bias = clipped_mean - raw_mean
        clipped_fallback_variance = float(
            np.mean(np.sum(eval_pi * clipped_values**2, axis=1)) - clipped_mean**2
        )
        raw_fallback_variance = float(
            np.mean(np.sum(eval_pi * action_targets**2, axis=1)) - raw_mean**2
        )
        clipped_ratios = []
        raw_ratios = []
        clipped_mse_ratios_to_raw_mean = []
        for candidate in eval_family:
            clipped_estimator = eval_baseline[:, None] + eval_pi / candidate * clipped_residual
            raw_estimator = eval_baseline[:, None] + eval_pi / candidate * raw_residual
            clipped_variance = float(
                np.mean(np.sum(candidate * clipped_estimator**2, axis=1)) - clipped_mean**2
            )
            raw_variance = float(
                np.mean(np.sum(candidate * raw_estimator**2, axis=1)) - raw_mean**2
            )
            clipped_ratios.append(clipped_variance / clipped_fallback_variance)
            raw_ratios.append(raw_variance / raw_fallback_variance)
            clipped_mse_ratios_to_raw_mean.append(
                (clipped_variance + clipped_bias**2)
                / (clipped_fallback_variance + clipped_bias**2)
            )

        for audit_size in config["audit_sizes"]:
            clipped_audit = direct_contextual_residual_audit(
                pi_action[:audit_size],
                family_action[:, :audit_size],
                clipped_target[:audit_size],
                baseline[:audit_size],
                ratio_lower,
                ratio_upper,
                residual_bound=config["residual_bound"],
                delta=config["delta"],
            )
            unclipped_audit = direct_contextual_residual_audit(
                pi_action[:audit_size],
                family_action[:, :audit_size],
                raw_target[:audit_size],
                baseline[:audit_size],
                ratio_lower,
                ratio_upper,
                residual_bound=1.0 + model.gamma * config["bootstrap_cap"],
                delta=config["delta"],
            )
            selected = clipped_audit.selected_index if clipped_audit.strictly_certified else 0
            raw_selected = unclipped_audit.selected_index if unclipped_audit.strictly_certified else 0
            records.append(
                {
                    "actor_seed": actor_seed,
                    "audit_size": audit_size,
                    "clipped_strict": clipped_audit.strictly_certified,
                    "clipped_selected_index": selected,
                    "clipped_variance_ratio": float(clipped_ratios[selected]),
                    "clipped_equal_sample_mse_ratio_to_raw_mean": float(
                        clipped_mse_ratios_to_raw_mean[selected]
                    ),
                    "clipped_bias_relative_to_raw_target": clipped_bias,
                    "unclipped_strict": unclipped_audit.strictly_certified,
                    "unclipped_selected_index": raw_selected,
                    "unclipped_variance_ratio": float(raw_ratios[raw_selected]),
                    "clip_rate": float(
                        np.mean(np.abs(raw_residual) > config["residual_bound"])
                    ),
                }
            )
        print(json.dumps({"progress": {"actor_seed": actor_seed}}), flush=True)

    summary = {}
    for audit_size in config["audit_sizes"]:
        rows = [row for row in records if row["audit_size"] == audit_size]
        clipped_count = sum(row["clipped_strict"] for row in rows)
        unclipped_count = sum(row["unclipped_strict"] for row in rows)
        summary[str(audit_size)] = {
            "independently_trained_actor_proposals": len(rows),
            "clipped_strict_count": clipped_count,
            "clipped_strict_rate_95_clopper_pearson": rate_interval(clipped_count, len(rows)),
            "mean_clipped_variance_ratio_with_fallback": float(
                np.mean([row["clipped_variance_ratio"] for row in rows])
            ),
            "mean_clipped_equal_sample_mse_ratio_to_raw_mean": float(
                np.mean([row["clipped_equal_sample_mse_ratio_to_raw_mean"] for row in rows])
            ),
            "mean_absolute_clipping_bias": float(
                np.mean([abs(row["clipped_bias_relative_to_raw_target"]) for row in rows])
            ),
            "unclipped_strict_count": unclipped_count,
            "unclipped_strict_rate_95_clopper_pearson": rate_interval(unclipped_count, len(rows)),
            "mean_unclipped_variance_ratio_with_fallback": float(
                np.mean([row["unclipped_variance_ratio"] for row in rows])
            ),
            "mean_clip_rate": float(np.mean([row["clip_rate"] for row in rows])),
        }
    output = {
        "config": config,
        "upstream_commit": "e20ea9bf31aea0b67230fcbee387f1b9d8fa2034",
        "estimand": (
            "one-step contextual FQE target; clipped and unclipped targets are audited separately, "
            "and each fallback uses the identical target transformation"
        ),
        "summary": summary,
        "records": records,
    }
    Path(args.output).write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
