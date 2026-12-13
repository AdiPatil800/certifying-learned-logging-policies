#!/usr/bin/env python3
"""Audit the authors' frozen BPO proposal on its one-step FQE target."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import ruamel.yaml as yaml
from scipy.stats import ttest_1samp

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party" / "BPO"
sys.path.insert(0, str(UPSTREAM))

from bpo import BPO_PPO  # noqa: E402
from common.configs import Config  # noqa: E402
from common.symlog import jsymexp  # noqa: E402
from run import make_env, make_envs, parse_policy_kwargs  # noqa: E402

from src.robust_bpo import (  # noqa: E402
    direct_contextual_block1_audit,
    ratio_banded_behavior_family,
)


def upstream_config(seed):
    configs = yaml.YAML(typ="safe").load((UPSTREAM / "configs.yaml").read_text())
    config = Config(configs["defaults"])
    config = config.update(configs["cartpole_ppo"])
    config = config.update(configs["ppo_bpo"])
    config = config.update({"run": {"seed": seed, "verbose": 0}})
    return config


def build_model(seed):
    config = upstream_config(seed)
    algo_kwargs = Config(config[config.algo])
    env = make_envs(
        config.run.n_envs, config.env.env_id, config.env.max_episode_steps
    )
    from common.wrappers import VecWrapper

    env = VecWrapper(env)
    eval_env = make_env(config.env.env_id, config.env.max_episode_steps)
    model = BPO_PPO(
        env,
        tensorboard_logdir=None,
        seed=seed,
        verbose=0,
        eval_env=eval_env,
        **parse_policy_kwargs(config),
    )
    return model, config, algo_kwargs


def policy_probabilities(model, observations):
    observations = np.asarray(observations, dtype=np.float32)
    features = model.policy.featurizer_state.apply_fn(
        model.policy.featurizer_state.params, observations
    )
    actor = model.policy.actor_state.apply_fn(model.policy.actor_state.params, features)
    proposal = model.policy.mu_state.apply_fn(model.policy.mu_state.params, features)
    return np.asarray(actor.probs_parameter()), np.asarray(proposal.probs_parameter())


def q_bootstrap(model, observations):
    observations = np.asarray(observations, dtype=np.float32)
    features = model.policy.featurizer_state.apply_fn(
        model.policy.featurizer_state.params, observations
    )
    actor = model.policy.actor_state.apply_fn(model.policy.actor_state.params, features)
    probabilities = actor.probs_parameter()
    q_values = model.policy.q_vf_state.apply_fn(
        model.policy.q_vf_state.target_params, features
    )
    if model.symlog_targets:
        q_values = jsymexp(q_values)
    value = jnp.sum(probabilities * q_values, axis=-1)
    upper = model.r_max / (1.0 - model.gamma)
    lower = model.r_min / (1.0 - model.gamma)
    return np.asarray(jnp.clip(value, lower, upper))


def independent_actor_states(model, sample_count, time_limit, seed):
    """Draw iid states from a declared random-time, survival-conditioned law."""

    rng = np.random.default_rng(seed)
    accepted = []
    attempts = 0
    while sum(len(batch) for batch in accepted) < sample_count:
        batch_size = min(20000, max(2048, sample_count))
        state = rng.uniform(-0.05, 0.05, size=(batch_size, 4))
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
            pi, _ = policy_probabilities(model, state[advance])
            actions = (rng.random(np.sum(advance)) > pi[:, 0]).astype(int)
            state[advance] = cartpole_next(state[advance], actions)
            alive[advance] = cartpole_stable(state[advance])
        # Preserve the original row order: appending inside the stage loop and
        # truncating the final batch would over-represent small burn-in times.
        accepted.append(sampled_state[captured])
    return np.concatenate(accepted, axis=0)[:sample_count].astype(np.float32), attempts


def cartpole_next(states, actions):
    states = np.asarray(states, dtype=float)
    actions = np.asarray(actions, dtype=int)
    x, x_dot, theta, theta_dot = states.T
    force = np.where(actions == 1, 10.0, -10.0)
    costheta = np.cos(theta)
    sintheta = np.sin(theta)
    total_mass = 1.1
    polemass_length = 0.05
    length = 0.5
    temp = (force + polemass_length * theta_dot**2 * sintheta) / total_mass
    thetaacc = (9.8 * sintheta - costheta * temp) / (
        length * (4.0 / 3.0 - 0.1 * costheta**2 / total_mass)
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


def cartpole_stable(states):
    return (np.abs(states[:, 2]) <= 0.2095) & (np.abs(states[:, 0]) <= 2.4)


def one_step_targets(model, states, actions):
    next_states = cartpole_next(states, actions)
    done = ~cartpole_stable(next_states)
    bootstrap = q_bootstrap(model, next_states)
    targets = 1.0 + model.gamma * (~done) * bootstrap
    return np.clip(targets, 0.0, model.r_max / (1.0 - model.gamma))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/robust_bpo_official_cartpole_audit.json"
    )
    parser.add_argument(
        "--output", default="results/robust_bpo_official_cartpole_audit.json"
    )
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    records = []

    for seed in config["seeds"]:
        model, _, _ = build_model(seed)
        model.train(
            config["checkpoint_steps"],
            num_eval_episodes=0,
            eval_freq=0,
            log_freq=0,
            stats_window_size=32,
        )
        maximum_audit = max(config["audit_sizes"])
        audit_states, attempts = independent_actor_states(
            model,
            maximum_audit,
            config["state_time_limit"],
            seed=100000 + seed,
        )
        pi, proposal = policy_probabilities(model, audit_states)
        family, ratio_lower, ratio_upper = ratio_banded_behavior_family(
            pi,
            proposal,
            config["candidate_interpolations"],
            ratio_cap=config["ratio_cap"],
        )
        rng = np.random.default_rng(200000 + seed)
        actions = np.asarray([rng.choice(2, p=row) for row in pi])
        targets = one_step_targets(model, audit_states, actions)
        for audit_size in config["audit_sizes"]:
            audit = direct_contextual_block1_audit(
                pi[:audit_size, :][np.arange(audit_size), actions[:audit_size]],
                family[:, :audit_size, :][
                    :, np.arange(audit_size), actions[:audit_size]
                ],
                targets[:audit_size],
                ratio_lower,
                ratio_upper,
                target_bound=model.r_max / (1.0 - model.gamma),
                delta=config["delta"],
            )
            records.append(
                {
                    "seed": seed,
                    "audit_size": audit_size,
                    "selected_index": audit.selected_index,
                    "selected_interpolation": config["candidate_interpolations"][audit.selected_index],
                    "strictly_certified": audit.strictly_certified,
                    "empirical_differences": audit.empirical_differences.tolist(),
                    "lower": audit.lower.tolist(),
                    "upper": audit.upper.tolist(),
                    "state_sampling_attempts": attempts,
                }
            )

        evaluation_states, evaluation_attempts = independent_actor_states(
            model,
            config["evaluation_states"],
            config["state_time_limit"],
            seed=300000 + seed,
        )
        eval_pi, eval_proposal = policy_probabilities(model, evaluation_states)
        eval_family, _, _ = ratio_banded_behavior_family(
            eval_pi,
            eval_proposal,
            config["candidate_interpolations"],
            ratio_cap=config["ratio_cap"],
        )
        all_targets = np.stack(
            [
                one_step_targets(
                    model,
                    evaluation_states,
                    np.full(config["evaluation_states"], action),
                )
                for action in range(2)
            ],
            axis=1,
        )
        mean = float(np.mean(np.sum(eval_pi * all_targets, axis=1)))
        baseline_second = float(np.mean(np.sum(eval_pi * all_targets**2, axis=1)))
        baseline_variance = baseline_second - mean**2
        final_record = next(
            row
            for row in records
            if row["seed"] == seed and row["audit_size"] == maximum_audit
        )
        selected = eval_family[final_record["selected_index"]]
        selected_second = float(
            np.mean(np.sum(eval_pi**2 * all_targets**2 / selected, axis=1))
        )
        plugin = eval_family[-1]
        plugin_second = float(
            np.mean(np.sum(eval_pi**2 * all_targets**2 / plugin, axis=1))
        )
        final_record.update(
            {
                "evaluation_state_attempts": evaluation_attempts,
                "evaluation_target_mean": mean,
                "evaluation_second_moment_ratio": selected_second / baseline_second,
                "evaluation_variance_ratio": (selected_second - mean**2) / baseline_variance,
                "plugin_evaluation_variance_ratio": (
                    plugin_second - mean**2
                )
                / baseline_variance,
                "mean_actor_proposal_total_variation": float(
                    np.mean(0.5 * np.sum(np.abs(eval_pi - eval_proposal), axis=1))
                ),
            }
        )

    final_records = [
        row for row in records if row["audit_size"] == maximum_audit
    ]
    plugin_ratios = np.asarray(
        [row["plugin_evaluation_variance_ratio"] for row in final_records],
        dtype=float,
    )
    benefit_test = ttest_1samp(plugin_ratios, popmean=1.0)
    output = {
        "config": config,
        "upstream_commit": "e20ea9bf31aea0b67230fcbee387f1b9d8fa2034",
        "upstream_environment": "authors' DiscreteCartpole",
        "target": "frozen one-step FQE target at the declared checkpoint",
        "state_law": "iid actor rollouts at a uniform time in [0,state_time_limit), conditioned on survival",
        "summary": {
            "seed_count": len(config["seeds"]),
            "strict_rate_at_maximum_audit": float(
                np.mean([row["strictly_certified"] for row in final_records])
            ),
            "mean_actor_proposal_total_variation": float(
                np.mean(
                    [row["mean_actor_proposal_total_variation"] for row in final_records]
                )
            ),
            "mean_plugin_evaluation_variance_ratio": float(
                np.mean(plugin_ratios)
            ),
            "plugin_ratio_one_sample_t_statistic": float(benefit_test.statistic),
            "plugin_ratio_two_sided_p_value": float(benefit_test.pvalue),
            "mean_selected_evaluation_variance_ratio": float(
                np.mean([row["evaluation_variance_ratio"] for row in final_records])
            ),
        },
        "records": records,
    }
    Path(args.output).write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
