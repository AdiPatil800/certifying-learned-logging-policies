#!/usr/bin/env python3
"""Continuous-action audit with a learned, ratio-banded Gaussian proposal."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad

from src.robust_bpo import (
    direct_contextual_density_block1_audit,
    ratio_banded_shifted_gaussian_family,
)


def outcome_probability(actions: np.ndarray, config: dict) -> np.ndarray:
    argument = config["outcome_slope"] * (actions - config["outcome_location"])
    sigmoid = 1.0 / (1.0 + np.exp(-np.clip(argument, -40.0, 40.0)))
    return config["outcome_floor"] + config["outcome_scale"] * sigmoid


def fit_proposal_mean(actions: np.ndarray, outcomes: np.ndarray, config: dict) -> float:
    """Success-weighted equal-variance Gaussian MLE from training data only."""

    success_count = int(np.sum(outcomes))
    if success_count == 0:
        return float(config["target_mean"])
    estimate = float(np.dot(actions, outcomes) / success_count)
    radius = float(config["proposal_mean_clip"])
    return float(np.clip(estimate, config["target_mean"] - radius, config["target_mean"] + radius))


def quadrature_truth(
    proposal_mean: float, config: dict
) -> tuple[np.ndarray, float, float]:
    """Post-selection truth from high-accuracy adaptive Gaussian quadrature."""

    _, _, _, _, normalizer = ratio_banded_shifted_gaussian_family(
        np.array([config["target_mean"]]),
        proposal_mean,
        config["candidate_interpolations"],
        ratio_cap=config["ratio_cap"],
        target_mean=config["target_mean"],
        target_standard_deviation=config["target_standard_deviation"],
    )
    target_location = float(config["target_mean"])
    target_scale = float(config["target_standard_deviation"])
    shift = (proposal_mean - target_location) / target_scale
    cap_log = np.log(config["ratio_cap"])
    tolerance = float(config["evaluation_absolute_tolerance"])
    intervals = [(-np.inf, np.inf)]
    if abs(shift) >= 1e-14:
        threshold_one = (-cap_log + 0.5 * shift**2) / shift
        threshold_two = (cap_log + 0.5 * shift**2) / shift
        action_lower = target_location + target_scale * min(
            threshold_one, threshold_two
        )
        action_upper = target_location + target_scale * max(
            threshold_one, threshold_two
        )
        intervals = [(-np.inf, action_lower), (action_lower, action_upper), (action_upper, np.inf)]

    def target_density(action: float) -> float:
        standardized = (action - target_location) / target_scale
        return float(
            np.exp(-0.5 * standardized**2) / (np.sqrt(2.0 * np.pi) * target_scale)
        )

    def success_probability(action: float) -> float:
        return float(outcome_probability(np.array([action]), config)[0])

    def banded_ratio(action: float) -> float:
        standardized = (action - target_location) / target_scale
        log_raw = shift * standardized - 0.5 * shift**2
        return float(np.exp(np.clip(log_raw, -cap_log, cap_log)) / normalizer)

    def integrate(function) -> float:
        return float(
            sum(
                quad(
                    function,
                    lower,
                    upper,
                    epsabs=tolerance / len(intervals),
                    epsrel=tolerance,
                    limit=200,
                )[0]
                for lower, upper in intervals
            )
        )

    target_mean = integrate(
        lambda action: target_density(action) * success_probability(action),
    )
    baseline_variance = target_mean - target_mean**2
    second_moment_difference = []
    for interpolation in config["candidate_interpolations"]:
        difference = integrate(
            lambda action: target_density(action)
            * (
                1.0
                / (1.0 - interpolation + interpolation * banded_ratio(action))
                - 1.0
            )
            * success_probability(action),
        )
        second_moment_difference.append(difference)
    second_moment_difference = np.asarray(second_moment_difference, dtype=float)
    variance_ratios = (baseline_variance + second_moment_difference) / baseline_variance
    return variance_ratios, target_mean, baseline_variance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/robust_bpo_continuous_gaussian.json"
    )
    parser.add_argument(
        "--output", default="results/robust_bpo_continuous_gaussian.json"
    )
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    rng = np.random.default_rng(config["seed"])
    maximum_audit = max(config["audit_sample_sizes"])
    interpolations = np.asarray(config["candidate_interpolations"], dtype=float)
    records: list[dict] = []

    for replicate in range(config["replicates"]):
        training_actions = rng.normal(
            config["target_mean"],
            config["target_standard_deviation"],
            size=config["training_samples"],
        )
        training_outcomes = rng.binomial(
            1, outcome_probability(training_actions, config)
        ).astype(float)
        proposal_mean = fit_proposal_mean(training_actions, training_outcomes, config)
        true_ratios, target_mean, baseline_variance = quadrature_truth(
            proposal_mean, config
        )
        true_differences = (true_ratios - 1.0) * baseline_variance

        audit_actions = rng.normal(
            config["target_mean"],
            config["target_standard_deviation"],
            size=maximum_audit,
        )
        audit_outcomes = rng.binomial(
            1, outcome_probability(audit_actions, config)
        ).astype(float)
        target_density, family_density, ratio_lower, ratio_upper, normalizer = (
            ratio_banded_shifted_gaussian_family(
                audit_actions,
                proposal_mean,
                interpolations,
                ratio_cap=config["ratio_cap"],
                target_mean=config["target_mean"],
                target_standard_deviation=config["target_standard_deviation"],
            )
        )

        for audit_size in config["audit_sample_sizes"]:
            audit = direct_contextual_density_block1_audit(
                target_density[:audit_size],
                family_density[:, :audit_size],
                audit_outcomes[:audit_size],
                ratio_lower,
                ratio_upper,
                target_bound=1.0,
                delta=config["delta"],
            )
            covered = bool(
                np.all(audit.lower <= true_differences + 1e-12)
                and np.all(true_differences <= audit.upper + 1e-12)
            )
            naive_index = int(np.argmin(audit.empirical_differences))
            selected_ratio = float(true_ratios[audit.selected_index])
            records.append(
                {
                    "replicate": replicate,
                    "audit_sample_size": audit_size,
                    "training_successes": int(np.sum(training_outcomes)),
                    "proposal_mean": proposal_mean,
                    "banded_proposal_normalizer": normalizer,
                    "target_estimand_mean": target_mean,
                    "selected_index": audit.selected_index,
                    "selected_interpolation": float(interpolations[audit.selected_index]),
                    "strictly_certified": audit.strictly_certified,
                    "selected_variance_ratio": selected_ratio,
                    "banded_plugin_variance_ratio": float(true_ratios[-1]),
                    "naive_selected_index": naive_index,
                    "naive_selected_variance_ratio": float(true_ratios[naive_index]),
                    "simultaneous_coverage": covered,
                    "covered_harmful_selection": bool(
                        covered and selected_ratio > 1.0 + 1e-12
                    ),
                }
            )

    summary = {}
    for audit_size in config["audit_sample_sizes"]:
        rows = [row for row in records if row["audit_sample_size"] == audit_size]
        summary[str(audit_size)] = {
            "strict_rate": float(np.mean([row["strictly_certified"] for row in rows])),
            "mean_selected_variance_ratio": float(
                np.mean([row["selected_variance_ratio"] for row in rows])
            ),
            "mean_banded_plugin_variance_ratio": float(
                np.mean([row["banded_plugin_variance_ratio"] for row in rows])
            ),
            "mean_naive_selected_variance_ratio": float(
                np.mean([row["naive_selected_variance_ratio"] for row in rows])
            ),
            "naive_harmful_selection_rate": float(
                np.mean([row["naive_selected_variance_ratio"] > 1.0 + 1e-12 for row in rows])
            ),
            "simultaneous_coverage": float(
                np.mean([row["simultaneous_coverage"] for row in rows])
            ),
            "covered_harmful_selection_rate": float(
                np.mean([row["covered_harmful_selection"] for row in rows])
            ),
        }

    output = {
        "config": config,
        "estimand": "mean bounded Bernoulli outcome under a standard Gaussian target policy",
        "proposal": (
            "success-weighted equal-variance Gaussian fit on training data, followed by "
            "analytically normalized global density-ratio banding"
        ),
        "audit": "independent target-policy actions and outcomes",
        "evaluation": (
            "post-selection adaptive Gaussian quadrature at declared tolerance; never used for selection"
        ),
        "summary": summary,
        "records": records,
    }
    Path(args.output).write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
