import unittest
from math import log, sqrt

import numpy as np

from src.robust_bpo import (
    anytime_empirical_bernstein_audit,
    anytime_betting_audit,
    budget_aware_variance_audit,
    baseline_pdis_structural_ranges,
    certified_behavior,
    direct_baseline_pdis_variance_audit,
    direct_block_variance_audit,
    direct_contextual_block1_audit,
    direct_contextual_density_block1_audit,
    direct_contextual_residual_audit,
    direct_vector_quadratic_risk_audit,
    exact_backward_certified_behavior,
    finite_family_paired_audit,
    direct_pdis_variance_audit,
    hoeffding_box,
    hoeffding_strict_power_sample_bound,
    importance_second_moment,
    interpolated_behavior_family,
    pilot_continuation_moment_box,
    rare_event_verification_instance,
    ratio_banded_behavior_family,
    ratio_banded_shifted_gaussian_family,
    ridge_prediction_noise_variance,
    separate_second_moment_audit,
    stagewise_certified_behavior_from_pilot,
    variance_optimal_behavior,
    tabular_pdis_moments,
    tabular_baseline_pdis_moments,
    tabular_doubly_optimal_design,
    worst_case_paired_difference,
)


class RobustBPOTest(unittest.TestCase):

    def test_vector_quadratic_risk_audit_matches_weighted_covariance_gap(self):
        rng = np.random.default_rng(20260722)
        sample_count = 12000
        center = np.array([0.4, -0.2])
        fallback = center + rng.choice([-1.0, 1.0], size=(sample_count, 2))
        candidate = np.stack(
            [fallback, center + 0.55 * rng.choice([-1.0, 1.0], size=(sample_count, 2))]
        )
        weight = np.diag([1.0, 2.0])
        audit = direct_vector_quadratic_risk_audit(
            candidate,
            fallback,
            np.ones((2, sample_count)),
            np.ones(sample_count),
            weight,
            np.array([0.0, -10.0]),
            np.array([0.0, 10.0]),
        )
        self.assertTrue(audit.strictly_certified)
        self.assertEqual(audit.selected_index, 1)
        self.assertLess(audit.upper[1], 0.0)

    def test_budget_aware_audit_certifies_only_when_declared_deployment_pays(self):
        rng = np.random.default_rng(20260723)
        audit_size = 4000
        fallback = rng.binomial(1, 0.5, size=audit_size).astype(float)
        candidate_estimate = 0.5 + 0.2 * rng.choice([-1.0, 1.0], size=audit_size)
        candidate_second = candidate_estimate[None, :] ** 2
        audit = budget_aware_variance_audit(
            candidate_second,
            fallback**2,
            fallback,
            (np.array([0.0]), np.array([1.0])),
            (0.0, 1.0),
            (0.0, 1.0),
            audit_budget=audit_size,
            deployment_budget=30000,
        )
        self.assertTrue(audit.strictly_certified)
        self.assertEqual(audit.selected_index, 0)
        mean_radius = sqrt(
            2.0 * float(np.var(fallback, ddof=1)) * log(8.0 / 0.05) / audit_size
        ) + 7.0 * log(8.0 / 0.05) / (3.0 * (audit_size - 1))
        self.assertAlmostEqual(
            audit.common_mean_interval[0], float(np.mean(fallback)) - mean_radius
        )
        self.assertAlmostEqual(
            audit.common_mean_interval[1], float(np.mean(fallback)) + mean_radius
        )

        uneconomic = budget_aware_variance_audit(
            candidate_second,
            fallback**2,
            fallback,
            (np.array([0.0]), np.array([1.0])),
            (0.0, 1.0),
            (0.0, 1.0),
            audit_budget=audit_size,
            deployment_budget=100,
        )
        self.assertFalse(uneconomic.strictly_certified)

    def test_generic_paired_audit_keeps_exact_fallback(self):
        samples = np.vstack([np.zeros(500), -0.4 + 0.1 * np.sin(np.arange(500))])
        audit = finite_family_paired_audit(samples, np.array([0.0, -0.5]), np.array([0.0, 0.0]))
        self.assertTrue(audit.strictly_certified)
        self.assertEqual(audit.selected_index, 1)

    def test_pairing_is_more_powerful_than_separate_second_moment_bounds(self):
        rng = np.random.default_rng(20260726)
        fallback = rng.uniform(0.2, 1.0, size=500)
        candidate = np.vstack([fallback, fallback - 0.1])
        paired = finite_family_paired_audit(
            candidate - fallback[None, :],
            np.array([0.0, -1.0]),
            np.array([0.0, 1.0]),
        )
        separate = separate_second_moment_audit(
            candidate,
            fallback,
            np.zeros(2),
            np.ones(2),
            (0.0, 1.0),
        )
        self.assertTrue(paired.strictly_certified)
        self.assertFalse(separate.strictly_certified)

    def test_ratio_banded_gaussian_family_is_normalized_and_globally_bounded(self):
        nodes, weights = np.polynomial.hermite.hermgauss(160)
        actions = np.sqrt(2.0) * nodes
        target, family, lower, upper, normalizer = (
            ratio_banded_shifted_gaussian_family(
                actions,
                0.9,
                [0.0, 0.2, 0.6, 1.0],
                ratio_cap=3.0,
            )
        )
        ratio = family / target[None, :]
        masses = np.sum(weights[None, :] * ratio, axis=1) / np.sqrt(np.pi)
        # Gauss--Hermite crosses the clipped-ratio kinks, so quadrature rather
        # than the analytic normalizer controls this numerical tolerance.
        self.assertTrue(np.allclose(masses, 1.0, atol=3e-4))
        self.assertTrue(np.all(ratio >= lower[:, None] - 1e-12))
        self.assertTrue(np.all(ratio <= upper[:, None] + 1e-12))
        self.assertGreater(normalizer, 1.0 / 3.0)
        self.assertLess(normalizer, 3.0)

    def test_continuous_density_audit_certifies_bounded_gaussian_design(self):
        rng = np.random.default_rng(20260721)
        actions = rng.normal(size=5000)
        target, family, lower, upper, _ = ratio_banded_shifted_gaussian_family(
            actions,
            0.9,
            [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0],
            ratio_cap=3.0,
        )
        probability = 0.05 + 0.90 / (1.0 + np.exp(-3.0 * (actions - 0.5)))
        outcomes = rng.binomial(1, probability).astype(float)
        audit = direct_contextual_density_block1_audit(
            target,
            family,
            outcomes,
            lower,
            upper,
            target_bound=1.0,
        )
        self.assertTrue(audit.strictly_certified)
        self.assertGreater(audit.selected_index, 0)
        self.assertLess(audit.upper[audit.selected_index], 0.0)

    def test_anytime_empirical_bernstein_audit_stops_safely(self):
        rng = np.random.default_rng(20260720)
        sample_count = 20000
        samples = np.vstack(
            [
                np.zeros(sample_count),
                rng.uniform(-1.0, 0.0, size=sample_count),
                rng.uniform(-0.25, 0.75, size=sample_count),
            ]
        )
        audit = anytime_empirical_bernstein_audit(
            samples,
            np.array([0.0, -1.0, -0.25]),
            np.array([0.0, 0.0, 0.75]),
            delta=0.05,
        )
        self.assertTrue(audit.strictly_certified)
        self.assertIsNotNone(audit.stopping_sample_size)
        self.assertEqual(audit.selected_index, 1)
        self.assertLess(audit.upper[audit.selected_index], 0.0)

    def test_anytime_betting_audit_stops_safely_and_beats_alpha_spending(self):
        rng = np.random.default_rng(20260724)
        sample_count = 10000
        samples = np.vstack(
            [
                np.zeros(sample_count),
                rng.uniform(-1.0, -0.15, size=sample_count),
                rng.uniform(-0.4, 0.6, size=sample_count),
            ]
        )
        lower = np.array([0.0, -1.0, -0.4])
        upper = np.array([0.0, 0.0, 0.6])
        betting = anytime_betting_audit(samples, lower, upper)
        spending = anytime_empirical_bernstein_audit(samples, lower, upper)
        self.assertTrue(betting.strictly_certified)
        self.assertEqual(betting.selected_index, 1)
        self.assertIsNotNone(betting.stopping_sample_size)
        if spending.stopping_sample_size is not None:
            self.assertLess(betting.stopping_sample_size, spending.stopping_sample_size)

    def test_anytime_betting_audit_falls_back_at_null(self):
        rng = np.random.default_rng(20260725)
        samples = np.vstack([np.zeros(20000), rng.uniform(-0.5, 0.5, 20000)])
        audit = anytime_betting_audit(
            samples,
            np.array([0.0, -0.5]),
            np.array([0.0, 0.5]),
        )
        self.assertFalse(audit.strictly_certified)
        self.assertEqual(audit.selected_index, 0)

    def test_anytime_empirical_bernstein_audit_falls_back_at_null(self):
        samples = np.zeros((2, 200), dtype=float)
        audit = anytime_empirical_bernstein_audit(
            samples,
            np.array([0.0, -1.0]),
            np.array([0.0, 1.0]),
        )
        self.assertFalse(audit.strictly_certified)
        self.assertIsNone(audit.stopping_sample_size)
        self.assertEqual(audit.selected_index, 0)
    @staticmethod
    def _simulate_tabular(pi, transition, reward, episodes, seed):
        rng = np.random.default_rng(seed)
        horizon, states, _ = pi.shape
        state_log = np.zeros((episodes, horizon + 1), dtype=int)
        action_log = np.zeros((episodes, horizon), dtype=int)
        reward_log = np.zeros((episodes, horizon), dtype=float)
        for episode in range(episodes):
            state_log[episode, 0] = rng.integers(states)
            for stage in range(horizon):
                state = state_log[episode, stage]
                action = rng.choice(pi.shape[2], p=pi[stage, state])
                next_state = rng.choice(states, p=transition[stage, state, action])
                action_log[episode, stage] = action
                reward_log[episode, stage] = reward[stage, state, action, next_state]
                state_log[episode, stage + 1] = next_state
        return state_log, action_log, reward_log

    def test_oracle_closed_form_beats_on_policy(self):
        pi = np.array([0.5, 0.5])
        g = np.array([0.01, 1.0])
        oracle = variance_optimal_behavior(pi, g)
        self.assertTrue(np.allclose(oracle, [1.0 / 11.0, 10.0 / 11.0]))
        self.assertLess(
            importance_second_moment(pi, oracle, g),
            importance_second_moment(pi, pi, g),
        )

    def test_plugin_reversal_can_be_catastrophically_worse(self):
        pi = np.array([0.5, 0.5])
        truth = np.array([0.01, 1.0])
        reversed_estimate = np.array([1.0, 0.01])
        plugin = variance_optimal_behavior(pi, reversed_estimate)
        ratio = importance_second_moment(pi, plugin, truth) / importance_second_moment(pi, pi, truth)
        self.assertGreater(ratio, 5.0)

    def test_paired_bound_is_exact_at_box_corner(self):
        pi = np.array([0.4, 0.6])
        mu = np.array([0.7, 0.3])
        lower = np.array([0.1, 0.2])
        upper = np.array([0.4, 0.9])
        bound = worst_case_paired_difference(pi, mu, lower, upper)
        corners = [
            np.array([x, y])
            for x in (lower[0], upper[0])
            for y in (lower[1], upper[1])
        ]
        brute = max(
            importance_second_moment(pi, mu, g) - importance_second_moment(pi, pi, g)
            for g in corners
        )
        self.assertAlmostEqual(bound, brute)

    def test_certified_behavior_is_never_worse_on_coverage_event(self):
        pi = np.array([0.5, 0.5])
        lower = np.array([0.005, 0.8])
        upper = np.array([0.02, 1.0])
        truth = np.array([0.01, 0.9])
        result = certified_behavior(pi, lower, upper)
        self.assertTrue(result.strictly_certified)
        self.assertLessEqual(result.worst_case_difference, 0.0)
        self.assertLessEqual(
            importance_second_moment(pi, result.behavior, truth),
            importance_second_moment(pi, pi, truth),
        )

    def test_uncertainty_forces_safe_on_policy_fallback(self):
        pi = np.array([0.5, 0.5])
        result = certified_behavior(pi, [0.0, 0.0], [1.0, 1.0])
        self.assertTrue(np.allclose(result.behavior, pi))
        self.assertEqual(result.interpolation, 0.0)
        self.assertFalse(result.strictly_certified)

    def test_hoeffding_box_covers_declared_means_in_seeded_draw(self):
        rng = np.random.default_rng(19)
        truth = np.array([0.1, 0.8])
        samples = [rng.binomial(1, mean, size=500) for mean in truth]
        means, lower, upper = hoeffding_box(samples, delta=0.05)
        self.assertEqual(means.shape, truth.shape)
        self.assertTrue(np.all(lower <= truth))
        self.assertTrue(np.all(truth <= upper))

    def test_hoeffding_strict_power_bound_is_smallest_sufficient_integer(self):
        width, gap, candidates, delta = 2.75, 0.18, 8, 0.05
        sample_count = hoeffding_strict_power_sample_bound(
            width, gap, candidates, delta=delta
        )
        log_term = log(2.0 * candidates / delta)

        def twice_radius(n):
            return 2.0 * width * sqrt(log_term / (2.0 * n))

        self.assertLess(twice_radius(sample_count), gap)
        self.assertGreaterEqual(twice_radius(sample_count - 1), gap)

    def test_residual_magnitude_bound_has_fourth_power_hoeffding_scaling(self):
        coefficient_width = 1.7
        residual_bound = 3.0
        uncentered_bound = 23.6
        gap = 0.02
        residual_n = hoeffding_strict_power_sample_bound(
            coefficient_width * residual_bound**2, gap, 8
        )
        uncentered_n = hoeffding_strict_power_sample_bound(
            coefficient_width * uncentered_bound**2, gap, 8
        )
        self.assertAlmostEqual(
            uncentered_n / residual_n,
            (uncentered_bound / residual_bound) ** 4,
            delta=1e-3,
        )

    def test_ridge_prediction_noise_formula_matches_monte_carlo(self):
        rng = np.random.default_rng(20260716)
        train = np.column_stack([np.ones(80), rng.normal(size=(80, 3))])
        evaluation = np.column_stack([np.ones(60), rng.normal(size=(60, 3))])
        variances = np.linspace(0.1, 1.0, len(train))
        penalty = 0.2
        exact = ridge_prediction_noise_variance(
            train, evaluation, variances, ridge_penalty=penalty
        )
        gram = train.T @ train + penalty * np.eye(train.shape[1])
        errors = []
        for _ in range(4000):
            noise = rng.normal(scale=np.sqrt(variances))
            coefficients = np.linalg.solve(gram, train.T @ noise)
            errors.append(np.mean((evaluation @ coefficients) ** 2))
        self.assertAlmostEqual(np.mean(errors), exact, delta=0.04 * exact)

    def test_backward_local_certificates_compose_globally(self):
        horizon, states, actions = 3, 2, 2
        pi = np.full((horizon, states, actions), 0.5)
        transition = np.zeros((horizon, states, actions, states))
        reward = np.zeros_like(transition)
        for stage in range(horizon):
            for state in range(states):
                transition[stage, state, 0, state] = 1.0
                transition[stage, state, 1, 1 - state] = 1.0
                reward[stage, state, 0, state] = 0.05 + 0.05 * stage
                reward[stage, state, 1, 1 - state] = 1.0 + 0.2 * state
        on_policy = tabular_pdis_moments(pi, pi, transition, reward, gamma=0.9)
        behavior, certified = exact_backward_certified_behavior(
            pi, transition, reward, gamma=0.9, grid_size=401
        )
        self.assertTrue(np.all(certified.second_moment[0] <= on_policy.second_moment[0] + 1e-12))
        self.assertTrue(np.any(certified.second_moment[0] < on_policy.second_moment[0] - 1e-4))
        self.assertFalse(np.allclose(behavior, pi))

    def test_tabular_dopt_oracle_lowers_control_variate_variance(self):
        horizon, states, actions = 2, 2, 2
        target = np.full((horizon, states, actions), 0.5)
        transition = np.zeros((horizon, states, actions, states))
        reward = np.zeros_like(transition)
        transition[0, :, 0, 0] = 1.0
        transition[0, :, 1, :] = 0.5
        transition[1, :, :, 0] = 1.0
        reward[1, 1, :, 0] = 1.0
        design = tabular_doubly_optimal_design(
            target, transition, reward, target_mixture=0.05
        )
        on_policy = tabular_baseline_pdis_moments(
            target, target, transition, reward, design.baseline
        )
        proposed = tabular_baseline_pdis_moments(
            target, design.behavior, transition, reward, design.baseline
        )
        self.assertTrue(np.allclose(proposed.value, on_policy.value))
        self.assertGreater(design.behavior[0, 0, 1], target[0, 0, 1])
        self.assertLess(proposed.second_moment[0, 0], on_policy.second_moment[0, 0])

    def test_baseline_pdis_audit_matches_exact_difference(self):
        horizon, states, actions = 2, 2, 2
        target = np.full((horizon, states, actions), 0.5)
        transition = np.zeros((horizon, states, actions, states))
        reward = np.zeros_like(transition)
        transition[0, :, 0, 0] = 1.0
        transition[0, :, 1, :] = 0.5
        transition[1, :, :, 0] = 1.0
        reward[1, 1, :, 0] = 1.0
        design = tabular_doubly_optimal_design(
            target, transition, reward, target_mixture=0.20
        )
        proposal = 0.5 * target + 0.5 * design.behavior
        family = np.stack([target, proposal])
        declared_lower, declared_upper = baseline_pdis_structural_ranges(
            target,
            family,
            design.baseline,
            transition > 0,
            reward,
            np.array([True, False]),
        )
        rng = np.random.default_rng(20260718)
        episode_count = 30000
        state_log = np.zeros((episode_count, horizon + 1), dtype=int)
        action_log = np.zeros((episode_count, horizon), dtype=int)
        reward_log = np.zeros((episode_count, horizon), dtype=float)
        for episode in range(episode_count):
            for stage in range(horizon):
                state = state_log[episode, stage]
                action = rng.choice(actions, p=target[stage, state])
                next_state = rng.choice(states, p=transition[stage, state, action])
                action_log[episode, stage] = action
                reward_log[episode, stage] = reward[stage, state, action, next_state]
                state_log[episode, stage + 1] = next_state
        audit = direct_baseline_pdis_variance_audit(
            state_log,
            action_log,
            reward_log,
            target,
            family,
            design.baseline,
            reward_bound=1.0,
            baseline_bound=1.0,
            declared_lower_bounds=declared_lower,
            declared_upper_bounds=declared_upper,
        )
        on_policy = tabular_baseline_pdis_moments(
            target, target, transition, reward, design.baseline
        ).second_moment[0, 0]
        exact = tabular_baseline_pdis_moments(
            target, proposal, transition, reward, design.baseline
        ).second_moment[0, 0] - on_policy
        self.assertEqual(audit.lower[0], 0.0)
        self.assertEqual(audit.upper[0], 0.0)
        self.assertAlmostEqual(audit.empirical_differences[1], exact, delta=0.01)
        self.assertLessEqual(audit.lower[1], exact)
        self.assertGreaterEqual(audit.upper[1], exact)

        raw_lower, raw_upper = baseline_pdis_structural_ranges(
            target,
            family,
            design.baseline,
            transition > 0,
            reward,
            np.array([True, False]),
            raw_on_policy_fallback=True,
        )
        raw_audit = direct_baseline_pdis_variance_audit(
            state_log,
            action_log,
            reward_log,
            target,
            family,
            design.baseline,
            reward_bound=1.0,
            baseline_bound=1.0,
            declared_lower_bounds=raw_lower,
            declared_upper_bounds=raw_upper,
            raw_on_policy_fallback=True,
        )
        raw_second = tabular_pdis_moments(
            target, target, transition, reward
        ).second_moment[0, 0]
        raw_exact = tabular_baseline_pdis_moments(
            target, proposal, transition, reward, design.baseline
        ).second_moment[0, 0] - raw_second
        self.assertEqual(raw_audit.lower[0], 0.0)
        self.assertEqual(raw_audit.upper[0], 0.0)
        self.assertAlmostEqual(raw_audit.empirical_differences[1], raw_exact, delta=0.01)
        self.assertLessEqual(raw_audit.lower[1], raw_exact)
        self.assertGreaterEqual(raw_audit.upper[1], raw_exact)

    def test_pilot_transport_box_covers_continuation_specific_moment(self):
        horizon, states, actions = 2, 1, 2
        target = np.array([[[0.5, 0.5]], [[0.3, 0.7]]])
        pilot = np.full_like(target, 0.5)
        continuation = target.copy()
        continuation[1, 0] = [0.2, 0.8]
        transition = np.ones((horizon, states, actions, states))
        reward = np.zeros_like(transition)
        reward[:, 0, 0, 0] = 0.1
        reward[:, 0, 1, 0] = 1.0
        states_log, actions_log, rewards_log = self._simulate_tabular(
            pilot, transition, reward, 20000, 31
        )
        box = pilot_continuation_moment_box(
            states_log,
            actions_log,
            rewards_log,
            stage=0,
            fold_indices=np.arange(20000),
            target_policy=target,
            pilot_policy=pilot,
            continuation_behavior=continuation,
            reward_bound=1.0,
            gamma=0.9,
            delta=0.05,
            simultaneous_functionals=4,
            interval_method="hoeffding",
        )
        oracle = tabular_pdis_moments(
            target, continuation, transition, reward, gamma=0.9
        ).continuation_moment[0]
        self.assertTrue(np.all(box.lower <= oracle))
        self.assertTrue(np.all(oracle <= box.upper))

    def test_stagewise_pilot_design_is_globally_safe_when_boxes_cover(self):
        horizon, states, actions = 2, 1, 2
        target = np.full((horizon, states, actions), 0.5)
        pilot = np.full_like(target, 0.5)
        transition = np.ones((horizon, states, actions, states))
        reward = np.zeros_like(transition)
        reward[:, 0, 0, 0] = 0.05
        reward[:, 0, 1, 0] = 1.0
        states_log, actions_log, rewards_log = self._simulate_tabular(
            pilot, transition, reward, 40000, 37
        )
        design = stagewise_certified_behavior_from_pilot(
            states_log,
            actions_log,
            rewards_log,
            target,
            pilot,
            reward_bound=1.0,
            gamma=0.9,
            delta=0.05,
            grid_size=401,
        )
        exact = tabular_pdis_moments(target, design.behavior, transition, reward, gamma=0.9)
        on_policy = tabular_pdis_moments(target, target, transition, reward, gamma=0.9)
        for stage, box in enumerate(design.boxes):
            oracle = exact.continuation_moment[stage]
            self.assertTrue(np.all(box.lower <= oracle))
            self.assertTrue(np.all(oracle <= box.upper))
        self.assertLessEqual(exact.second_moment[0, 0], on_policy.second_moment[0, 0] + 1e-12)

    def test_direct_trajectory_audit_covers_and_selects_safe_logger(self):
        horizon, states, actions = 3, 1, 2
        target = np.tile(np.array([0.8, 0.2]), (horizon, states, 1))
        proposal = np.tile(np.array([0.3, 0.7]), (horizon, states, 1))
        transition = np.ones((horizon, states, actions, states))
        reward = np.zeros_like(transition)
        reward[:, 0, 0, 0] = 0.05
        reward[:, 0, 1, 0] = 1.0
        states_log, actions_log, rewards_log = self._simulate_tabular(
            target, transition, reward, 60000, 41
        )
        family = interpolated_behavior_family(
            target, proposal, [0.0, 0.1, 0.2, 0.3, 0.4]
        )
        audit = direct_pdis_variance_audit(
            states_log,
            actions_log,
            rewards_log,
            target,
            family,
            reward_bound=1.0,
            gamma=0.9,
            delta=0.05,
        )
        baseline = tabular_pdis_moments(
            target, target, transition, reward, gamma=0.9
        ).second_moment[0, 0]
        true_differences = np.asarray(
            [
                tabular_pdis_moments(target, behavior, transition, reward, gamma=0.9)
                .second_moment[0, 0]
                - baseline
                for behavior in family
            ]
        )
        self.assertTrue(np.all(audit.lower <= true_differences + 1e-12))
        self.assertTrue(np.all(true_differences <= audit.upper + 1e-12))
        self.assertTrue(audit.strictly_certified)
        self.assertLess(true_differences[audit.selected_index], 0.0)

    def test_direct_audit_under_distinct_known_logger(self):
        horizon, states, actions = 2, 1, 2
        target = np.tile(np.array([0.8, 0.2]), (horizon, states, 1))
        audit_logger = np.full_like(target, 0.5)
        proposal = np.tile(np.array([0.4, 0.6]), (horizon, states, 1))
        transition = np.ones((horizon, states, actions, states))
        reward = np.zeros_like(transition)
        reward[:, 0, 0, 0] = 0.1
        reward[:, 0, 1, 0] = 1.0
        states_log, actions_log, rewards_log = self._simulate_tabular(
            audit_logger, transition, reward, 80000, 43
        )
        family = interpolated_behavior_family(target, proposal, [0.0, 0.2, 0.4])
        audit = direct_pdis_variance_audit(
            states_log,
            actions_log,
            rewards_log,
            target,
            family,
            audit_policy=audit_logger,
            reward_bound=1.0,
            gamma=0.9,
            delta=0.05,
        )
        baseline = tabular_pdis_moments(
            target, target, transition, reward, gamma=0.9
        ).second_moment[0, 0]
        truth = np.asarray(
            [
                tabular_pdis_moments(target, behavior, transition, reward, gamma=0.9)
                .second_moment[0, 0]
                - baseline
                for behavior in family
            ]
        )
        self.assertTrue(np.all(audit.lower <= truth + 1e-12))
        self.assertTrue(np.all(truth <= audit.upper + 1e-12))

    def test_short_block_audit_handles_imperfect_fixed_bootstrap(self):
        block_length, states, actions = 2, 2, 2
        target = np.tile(np.array([0.75, 0.25]), (block_length, states, 1))
        audit_logger = np.full_like(target, 0.5)
        proposal = np.tile(np.array([0.35, 0.65]), (block_length, states, 1))
        transition = np.zeros((block_length, states, actions, states))
        reward = np.zeros_like(transition)
        for stage in range(block_length):
            for state in range(states):
                transition[stage, state, 0, state] = 1.0
                transition[stage, state, 1, 1 - state] = 1.0
                reward[stage, state, 0, state] = 0.05
                reward[stage, state, 1, 1 - state] = 1.0
        bootstrap = np.array([0.4, -0.2])  # deliberately not the true value
        states_log, actions_log, rewards_log = self._simulate_tabular(
            audit_logger, transition, reward, 80000, 47
        )
        family = interpolated_behavior_family(
            target, proposal, [0.0, 0.1, 0.2, 0.3]
        )
        audit = direct_block_variance_audit(
            states_log,
            actions_log,
            rewards_log,
            target,
            family,
            bootstrap,
            audit_policy=audit_logger,
            reward_bound=1.0,
            bootstrap_bound=0.4,
            gamma=0.9,
            delta=0.05,
        )
        baseline = tabular_pdis_moments(
            target,
            target,
            transition,
            reward,
            gamma=0.9,
            terminal_value=bootstrap,
        )
        truth = []
        for behavior in family:
            exact = tabular_pdis_moments(
                target,
                behavior,
                transition,
                reward,
                gamma=0.9,
                terminal_value=bootstrap,
            )
            self.assertTrue(np.allclose(exact.value, baseline.value))
            truth.append(float(np.mean(exact.second_moment[0] - baseline.second_moment[0])))
        truth = np.asarray(truth)
        self.assertTrue(np.all(audit.lower <= truth + 1e-12))
        self.assertTrue(np.all(truth <= audit.upper + 1e-12))
        self.assertTrue(audit.strictly_certified)
        self.assertLess(truth[audit.selected_index], 0.0)

    def test_contextual_ratio_banded_audit_certifies_neural_style_proposal(self):
        rng = np.random.default_rng(53)
        context_count = 100000
        context = rng.integers(0, 2, size=context_count)
        target_rows = np.array([[0.8, 0.2], [0.65, 0.35]])
        proposal_rows = np.array([[0.25, 0.75], [0.2, 0.8]])
        pi = target_rows[context]
        proposal = proposal_rows[context]
        family, ratio_lower, ratio_upper = ratio_banded_behavior_family(
            pi, proposal, [0.0, 0.2, 0.4, 0.6], ratio_cap=3.0
        )
        actions = np.asarray(
            [rng.choice(2, p=pi[row]) for row in range(context_count)]
        )
        target_table = np.array([[0.1, 1.0], [0.2, 1.2]])
        targets = target_table[context, actions]
        audit = direct_contextual_block1_audit(
            pi[np.arange(context_count), actions],
            family[:, np.arange(context_count), actions],
            targets,
            ratio_lower,
            ratio_upper,
            target_bound=1.2,
            delta=0.05,
        )
        truth = []
        for candidate in family:
            difference = np.sum(
                pi * (pi / candidate - 1.0) * target_table[context] ** 2,
                axis=1,
            )
            truth.append(float(np.mean(difference)))
        truth = np.asarray(truth)
        self.assertTrue(np.all(audit.lower <= truth + 1e-12))
        self.assertTrue(np.all(truth <= audit.upper + 1e-12))
        self.assertTrue(audit.strictly_certified)
        self.assertLess(truth[audit.selected_index], 0.0)

    def test_frozen_baseline_residual_audit_matches_full_estimator_variance(self):
        rng = np.random.default_rng(59)
        sample_count = 100000
        context = rng.integers(0, 2, size=sample_count)
        target_rows = np.array([[0.6, 0.4], [0.7, 0.3]])
        proposal_rows = np.array([[0.25, 0.75], [0.3, 0.7]])
        outcome_rows = np.array([[0.2, 1.4], [0.4, 1.6]])
        baseline_rows = np.array([0.5, 0.8])
        pi = target_rows[context]
        proposal = proposal_rows[context]
        family, ratio_lower, ratio_upper = ratio_banded_behavior_family(
            pi, proposal, [0.0, 0.2, 0.4, 0.6], ratio_cap=3.0
        )
        actions = np.asarray(
            [rng.choice(2, p=pi[row]) for row in range(sample_count)]
        )
        outcomes = outcome_rows[context, actions]
        baseline = baseline_rows[context]
        audit = direct_contextual_residual_audit(
            pi[np.arange(sample_count), actions],
            family[:, np.arange(sample_count), actions],
            outcomes,
            baseline,
            ratio_lower,
            ratio_upper,
            residual_bound=1.1,
            delta=0.05,
        )
        base_second = np.mean(np.sum(pi * outcome_rows[context] ** 2, axis=1))
        truth = []
        for candidate in family:
            full_estimator = baseline[:, None] + pi / candidate * (
                outcome_rows[context] - baseline[:, None]
            )
            candidate_second = np.mean(
                np.sum(candidate * full_estimator**2, axis=1)
            )
            truth.append(candidate_second - base_second)
        truth = np.asarray(truth)
        self.assertTrue(np.all(audit.lower <= truth + 1e-12))
        self.assertTrue(np.all(truth <= audit.upper + 1e-12))
        self.assertTrue(audit.strictly_certified)
        self.assertLess(truth[audit.selected_index], 0.0)

    def test_rare_event_verification_lower_bound_is_exponential(self):
        small = rare_event_verification_instance(8)
        large = rare_event_verification_instance(9)
        self.assertGreater(small.worse_world_difference, 0.0)
        self.assertLess(small.better_world_difference, 0.0)
        self.assertAlmostEqual(
            small.audit_rare_probability_upper,
            2.0 * small.target_rare_probability,
        )
        self.assertGreater(small.adaptive_sample_lower_bound, 0)
        self.assertGreaterEqual(large.sample_lower_bound, 2 * small.sample_lower_bound - 2)


if __name__ == "__main__":
    unittest.main()
