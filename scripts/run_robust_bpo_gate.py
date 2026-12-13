#!/usr/bin/env python3
"""Controlled gate for plug-in versus confidence-safe behavior design."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.robust_bpo import (
    certified_behavior,
    hoeffding_box,
    importance_second_moment,
    variance_optimal_behavior,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/robust_bpo_gate.json")
    parser.add_argument("--output", default="results/robust_bpo_gate.json")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    rng = np.random.default_rng(config["seed"])
    pi = np.asarray(config["target_policy"], dtype=float)
    records = []
    for scenario, truth_list in config["scenarios"].items():
        truth = np.asarray(truth_list, dtype=float)
        on_policy = importance_second_moment(pi, pi, truth)
        oracle_mu = variance_optimal_behavior(pi, truth)
        oracle = importance_second_moment(pi, oracle_mu, truth)
        for sample_size in config["sample_sizes"]:
            for replicate in range(config["replicates"]):
                samples = [rng.binomial(1, mean, size=sample_size) for mean in truth]
                means, lower, upper = hoeffding_box(samples, delta=config["delta"])
                plugin_mu = variance_optimal_behavior(
                    pi, means, probability_floor=config["probability_floor"]
                )
                certified = certified_behavior(
                    pi, lower, upper, grid_size=config["interpolation_grid_size"]
                )
                plugin = importance_second_moment(pi, plugin_mu, truth)
                safe = importance_second_moment(pi, certified.behavior, truth)
                covered = bool(np.all(lower <= truth) and np.all(truth <= upper))
                records.append(
                    {
                        "scenario": scenario,
                        "sample_size": sample_size,
                        "replicate": replicate,
                        "covered": covered,
                        "on_policy_second_moment": on_policy,
                        "oracle_second_moment": oracle,
                        "plugin_second_moment": plugin,
                        "certified_second_moment": safe,
                        "plugin_ratio_to_on_policy": plugin / on_policy,
                        "certified_ratio_to_on_policy": safe / on_policy,
                        "certified_interpolation": certified.interpolation,
                        "strictly_certified": certified.strictly_certified,
                        "paired_upper_bound": certified.worst_case_difference,
                    }
                )
    summary = []
    for scenario in config["scenarios"]:
        for sample_size in config["sample_sizes"]:
            rows = [
                row
                for row in records
                if row["scenario"] == scenario and row["sample_size"] == sample_size
            ]
            summary.append(
                {
                    "scenario": scenario,
                    "sample_size": sample_size,
                    "coverage": float(np.mean([row["covered"] for row in rows])),
                    "plugin_mean_ratio": float(np.mean([row["plugin_ratio_to_on_policy"] for row in rows])),
                    "plugin_worse_rate": float(np.mean([row["plugin_ratio_to_on_policy"] > 1 for row in rows])),
                    "certified_mean_ratio": float(np.mean([row["certified_ratio_to_on_policy"] for row in rows])),
                    "certified_worse_on_coverage_rate": float(
                        np.mean(
                            [
                                row["certified_ratio_to_on_policy"] > 1 + 1e-12
                                for row in rows
                                if row["covered"]
                            ]
                        )
                    ),
                    "strict_certificate_rate": float(np.mean([row["strictly_certified"] for row in rows])),
                }
            )
    output = {
        "config": config,
        "summary": summary,
        "records_count": len(records),
        "records_path": str(Path(args.output).with_suffix(".records.jsonl")),
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    records_path = output_path.with_suffix(".records.jsonl")
    records_path.write_text(
        "".join(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n" for record in records)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
