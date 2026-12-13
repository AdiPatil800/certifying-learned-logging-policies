#!/usr/bin/env python3
"""Neural residual proposal for the frozen official CartPole actor audit."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax

from scripts.run_robust_bpo_official_cartpole_residual import (
    batched_policy,
    batched_targets,
    main as run_residual_audit,
)
from src.robust_bpo import ratio_banded_behavior_family


STATE_SCALE = np.asarray([2.4, 2.5, 0.2095, 3.0], dtype=np.float32)


def normalized_states(states):
    return np.asarray(states, dtype=np.float32) / STATE_SCALE


def initialize_mlp(key, widths):
    keys = jax.random.split(key, len(widths) - 1)
    parameters = []
    for layer_key, input_width, output_width in zip(keys, widths[:-1], widths[1:]):
        limit = np.sqrt(6.0 / (input_width + output_width))
        weights = jax.random.uniform(
            layer_key,
            (input_width, output_width),
            minval=-limit,
            maxval=limit,
        )
        parameters.append((weights, jnp.zeros(output_width)))
    return tuple(parameters)


def apply_mlp(parameters, inputs):
    activations = inputs
    for weights, bias in parameters[:-1]:
        activations = jnp.tanh(activations @ weights + bias)
    weights, bias = parameters[-1]
    return activations @ weights + bias


def train_baseline(inputs, targets, config, rng):
    target_mean = float(np.mean(targets))
    target_scale = max(float(np.std(targets)), 1e-6)
    standardized_targets = (targets - target_mean) / target_scale
    key = jax.random.PRNGKey(int(rng.integers(0, 2**31 - 1)))
    widths = [inputs.shape[1], *config["hidden_widths"], 1]
    parameters = initialize_mlp(key, widths)
    optimizer = optax.adam(config["learning_rate"])
    optimizer_state = optimizer.init(parameters)

    @jax.jit
    def step(current, state, batch_inputs, batch_targets):
        def loss_fn(candidate):
            predictions = apply_mlp(candidate, batch_inputs)[:, 0]
            return jnp.mean((predictions - batch_targets) ** 2)

        loss, gradients = jax.value_and_grad(loss_fn)(current)
        updates, state = optimizer.update(gradients, state, current)
        return optax.apply_updates(current, updates), state, loss

    for _ in range(config["baseline_steps"]):
        indices = rng.integers(0, len(inputs), size=config["batch_size"])
        parameters, optimizer_state, _ = step(
            parameters,
            optimizer_state,
            jnp.asarray(inputs[indices]),
            jnp.asarray(standardized_targets[indices]),
        )
    return {
        "parameters": parameters,
        "target_mean": target_mean,
        "target_scale": target_scale,
    }


def predict_baseline(baseline_model, states):
    standardized = np.asarray(
        apply_mlp(
            baseline_model["parameters"], jnp.asarray(normalized_states(states))
        )[:, 0]
    )
    return (
        baseline_model["target_mean"]
        + baseline_model["target_scale"] * standardized
    )


def train_moments(inputs, actions, squared_residuals, config, rng):
    moment_scale = max(float(np.mean(squared_residuals)), 1e-8)
    scaled_targets = squared_residuals / moment_scale
    key = jax.random.PRNGKey(int(rng.integers(0, 2**31 - 1)))
    widths = [inputs.shape[1], *config["hidden_widths"], 2]
    parameters = initialize_mlp(key, widths)
    optimizer = optax.adam(config["learning_rate"])
    optimizer_state = optimizer.init(parameters)

    @jax.jit
    def step(current, state, batch_inputs, batch_actions, batch_targets):
        def loss_fn(candidate):
            raw = apply_mlp(candidate, batch_inputs)
            predictions = jax.nn.softplus(
                raw[jnp.arange(len(batch_actions)), batch_actions]
            )
            return jnp.mean(optax.huber_loss(predictions, batch_targets, delta=1.0))

        loss, gradients = jax.value_and_grad(loss_fn)(current)
        updates, state = optimizer.update(gradients, state, current)
        return optax.apply_updates(current, updates), state, loss

    for _ in range(config["moment_steps"]):
        indices = rng.integers(0, len(inputs), size=config["batch_size"])
        parameters, optimizer_state, _ = step(
            parameters,
            optimizer_state,
            jnp.asarray(inputs[indices]),
            jnp.asarray(actions[indices]),
            jnp.asarray(scaled_targets[indices]),
        )
    return {"parameters": parameters, "moment_scale": moment_scale}


def learn_neural_residual_design(model, states, config, rng):
    probabilities = batched_policy(model, states)
    actions = np.asarray([rng.choice(2, p=row) for row in probabilities])
    targets = batched_targets(model, states, actions, config["bootstrap_cap"])
    inputs = normalized_states(states)
    baseline_model = train_baseline(inputs, targets, config, rng)
    target_upper = 1.0 + model.gamma * config["bootstrap_cap"]
    baseline = np.clip(predict_baseline(baseline_model, states), 0.0, target_upper)
    residual = np.clip(
        targets - baseline,
        -config["residual_bound"],
        config["residual_bound"],
    )
    moment_model = train_moments(inputs, actions, residual**2, config, rng)
    return baseline_model, moment_model


def neural_candidate_design(model, states, baseline_model, moment_model, config):
    probabilities = batched_policy(model, states)
    target_upper = 1.0 + model.gamma * config["bootstrap_cap"]
    baseline = np.clip(predict_baseline(baseline_model, states), 0.0, target_upper)
    raw_moments = apply_mlp(
        moment_model["parameters"], jnp.asarray(normalized_states(states))
    )
    moments = np.maximum(
        np.asarray(jax.nn.softplus(raw_moments)) * moment_model["moment_scale"],
        1e-8,
    )
    proposal = probabilities * np.sqrt(moments)
    proposal /= proposal.sum(axis=1, keepdims=True)
    family, ratio_lower, ratio_upper = ratio_banded_behavior_family(
        probabilities,
        proposal,
        config["candidate_interpolations"],
        ratio_cap=config["ratio_cap"],
    )
    return probabilities, baseline, family, ratio_lower, ratio_upper


if __name__ == "__main__":
    run_residual_audit(
        learn_design=learn_neural_residual_design,
        build_candidates=neural_candidate_design,
        default_config="configs/robust_bpo_official_cartpole_neural_residual.json",
        default_output="results/robust_bpo_official_cartpole_neural_residual.json",
    )
