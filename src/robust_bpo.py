"""Confidence-safe behavior-policy design for importance sampling.

The functions in this module operate at one state (or one declared stratum).
For target action probabilities ``pi`` and nonnegative conditional second
moments ``g``, the importance-sampling second moment under logger ``mu`` is

    S(mu, g) = sum_a pi[a] ** 2 * g[a] / mu[a].

Variance comparisons equal second-moment comparisons because the estimand mean
is independent of the logger.  The implementation never substitutes an
estimated second moment into a claim about the true variance without a
simultaneous confidence box.

Paper map: ``worst_case_paired_difference`` implements the conditional box
construction; every ``direct_*_audit`` implements Proposition 1 and Theorem 1;
``direct_vector_quadratic_risk_audit`` implements the vector/PSD extension;
``anytime_betting_audit`` and ``budget_aware_variance_audit`` implement the
optional-stopping and finite-deployment decisions;
``tabular_pdis_moments`` and ``stagewise_certified_behavior_from_pilot`` test
Theorem 2; ``direct_block_variance_audit`` implements main-paper Proposition 2
(supplement Proposition 4); and
``rare_event_verification_instance`` is the executable construction for
Theorem 3. Function docstrings identify estimator-specific identities.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import erf, floor, log, sqrt
from typing import Iterable

import numpy as np


def _probability_vector(values: Iterable[float], name: str) -> np.ndarray:
    vector = np.asarray(tuple(values), dtype=float)
    if vector.ndim != 1 or vector.size < 2:
        raise ValueError(f"{name} must be a one-dimensional vector with at least two actions")
    if not np.all(np.isfinite(vector)) or np.any(vector < 0):
        raise ValueError(f"{name} must contain finite nonnegative entries")
    total = float(vector.sum())
    if total <= 0:
        raise ValueError(f"{name} must have positive mass")
    return vector / total


def _moment_vector(values: Iterable[float], name: str) -> np.ndarray:
    vector = np.asarray(tuple(values), dtype=float)
    if vector.ndim != 1 or vector.size < 2:
        raise ValueError(f"{name} must be a one-dimensional vector with at least two actions")
    if not np.all(np.isfinite(vector)) or np.any(vector < 0):
        raise ValueError(f"{name} must contain finite nonnegative entries")
    return vector


def importance_second_moment(
    pi: Iterable[float], mu: Iterable[float], g: Iterable[float]
) -> float:
    """Return ``sum pi^2 g / mu``, enforcing support where it matters."""

    pi_v = _probability_vector(pi, "pi")
    mu_v = _probability_vector(mu, "mu")
    g_v = _moment_vector(g, "g")
    if not (pi_v.shape == mu_v.shape == g_v.shape):
        raise ValueError("pi, mu, and g must have the same shape")
    active = (pi_v > 0) & (g_v > 0)
    if np.any(mu_v[active] <= 0):
        return float("inf")
    terms = np.zeros_like(pi_v)
    terms[active] = pi_v[active] ** 2 * g_v[active] / mu_v[active]
    return float(terms.sum())


def variance_optimal_behavior(
    pi: Iterable[float], g: Iterable[float], *, probability_floor: float = 0.0
) -> np.ndarray:
    """Closed-form variance-optimal logger for known second moments.

    The unconstrained solution is proportional to ``pi * sqrt(g)``.  A floor
    can be imposed for numerical experiments, after which the distribution is
    the exact Euclidean clipping/renormalization solution only for two actions;
    it is used here solely to prevent a plug-in estimate from deleting support.
    Confidence-safe routines do not rely on the floor for validity.
    """

    pi_v = _probability_vector(pi, "pi")
    g_v = _moment_vector(g, "g")
    if pi_v.shape != g_v.shape:
        raise ValueError("pi and g must have the same shape")
    if probability_floor < 0 or probability_floor * pi_v.size >= 1:
        raise ValueError("probability_floor must be nonnegative and feasible")
    scores = pi_v * np.sqrt(g_v)
    if float(scores.sum()) == 0:
        result = pi_v.copy()
    else:
        result = scores / scores.sum()
    if probability_floor > 0:
        result = np.maximum(result, probability_floor)
        result /= result.sum()
    return result


def worst_case_paired_difference(
    pi: Iterable[float],
    mu: Iterable[float],
    lower: Iterable[float],
    upper: Iterable[float],
) -> float:
    """Worst-case ``S(mu,g)-S(pi,g)`` over a rectangular moment set."""

    pi_v = _probability_vector(pi, "pi")
    mu_v = _probability_vector(mu, "mu")
    lower_v = _moment_vector(lower, "lower")
    upper_v = _moment_vector(upper, "upper")
    if not (pi_v.shape == mu_v.shape == lower_v.shape == upper_v.shape):
        raise ValueError("all inputs must have the same shape")
    if np.any(lower_v > upper_v):
        raise ValueError("lower endpoints cannot exceed upper endpoints")
    if np.any((pi_v > 0) & (mu_v <= 0)):
        return float("inf")
    coefficients = pi_v**2 / mu_v - pi_v
    endpoint = np.where(coefficients >= 0, upper_v, lower_v)
    return float(np.dot(coefficients, endpoint))


@dataclass(frozen=True)
class CertifiedBehavior:
    behavior: np.ndarray
    robust_behavior: np.ndarray
    interpolation: float
    worst_case_difference: float
    strictly_certified: bool


@dataclass(frozen=True)
class TabularMomentRecursion:
    value: np.ndarray
    second_moment: np.ndarray
    continuation_moment: np.ndarray


@dataclass(frozen=True)
class TabularDoublyOptimalDesign:
    """Tabular implementation of Liu, Chen, and Zhang (ICLR 2025).

    ``baseline`` is the fitted action-value function, ``behavior`` is the
    closed-form behavior proposal computed from the fitted model, and
    ``uncertainty_value`` is their backward ``u`` recursion.  The object is a
    proposal learner only; finite-sample no-harm claims require an independent
    audit.
    """

    behavior: np.ndarray
    baseline: np.ndarray
    uncertainty_value: np.ndarray
    state_value: np.ndarray


@dataclass(frozen=True)
class PilotMomentBox:
    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    counts: np.ndarray
    deterministic_bound: float


@dataclass(frozen=True)
class StagewiseCertifiedDesign:
    behavior: np.ndarray
    boxes: tuple[PilotMomentBox, ...]
    interpolations: np.ndarray
    strict_certificates: np.ndarray


@dataclass(frozen=True)
class DirectVarianceAudit:
    selected_index: int
    selected_behavior: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    empirical_differences: np.ndarray
    deterministic_lower_bounds: np.ndarray
    deterministic_upper_bounds: np.ndarray
    strictly_certified: bool
    paired_samples: np.ndarray | None = None


@dataclass(frozen=True)
class AnytimeVarianceAudit:
    """First strict certificate from an alpha-spending audit, if one occurs."""

    stopping_sample_size: int | None
    selected_index: int
    lower: np.ndarray
    upper: np.ndarray
    empirical_differences: np.ndarray
    strictly_certified: bool


@dataclass(frozen=True)
class BettingVarianceAudit:
    """First no-harm rejection from family-wise predictable betting e-processes."""

    stopping_sample_size: int | None
    selected_index: int
    log_e_values: np.ndarray
    empirical_differences: np.ndarray
    strictly_certified: bool


@dataclass(frozen=True)
class BudgetAwareAudit:
    """Decision comparing future candidate data with reusable on-policy audit data."""

    selected_index: int | None
    upper_total_variance_differences: np.ndarray
    empirical_total_variance_differences: np.ndarray
    common_mean_interval: tuple[float, float]
    strictly_certified: bool


@dataclass(frozen=True)
class RareEventVerificationInstance:
    horizon: int
    target_rare_probability: float
    proposal_rare_probability: float
    audit_rare_probability_upper: float
    proposal_epsilon: float
    worse_world_difference: float
    better_world_difference: float
    rare_return_better_world: float
    sample_lower_bound: int
    adaptive_sample_lower_bound: int


def finite_family_paired_audit(
    paired_samples: np.ndarray,
    deterministic_lower_bounds: np.ndarray,
    deterministic_upper_bounds: np.ndarray,
    *,
    target_index: int = 0,
    delta: float = 0.05,
    interval_method: str = "empirical_bernstein",
) -> DirectVarianceAudit:
    """Apply Theorem 1 to already constructed paired audit variables.

    This estimator-agnostic entry point supports scalar variance, common-mean
    quadratic risk, and vector/PSD risk.  Row ``target_index`` must be the exact
    fallback difference and is set to the deterministic interval ``[0,0]``.
    The finite-sample selection guarantee is carried by the simultaneous upper
    endpoints.  For empirical Bernstein, the symmetric lower endpoints are
    retained as diagnostics and are not used by the no-harm decision.
    """

    samples = np.asarray(paired_samples, dtype=float)
    lower_bound = np.asarray(deterministic_lower_bounds, dtype=float)
    upper_bound = np.asarray(deterministic_upper_bounds, dtype=float)
    if samples.ndim != 2 or samples.shape[0] < 1 or samples.shape[1] < 2:
        raise ValueError("paired_samples must have shape [M,N] with N at least two")
    candidate_count, sample_count = samples.shape
    if lower_bound.shape != (candidate_count,) or upper_bound.shape != (candidate_count,):
        raise ValueError("deterministic ranges must have one entry per candidate")
    if not 0 <= target_index < candidate_count or not 0 < delta < 1:
        raise ValueError("invalid target_index or delta")
    if interval_method not in {"hoeffding", "empirical_bernstein"}:
        raise ValueError("interval_method must be hoeffding or empirical_bernstein")
    if not np.all(np.isfinite(samples)) or not np.all(np.isfinite(lower_bound)) or not np.all(
        np.isfinite(upper_bound)
    ):
        raise ValueError("samples and deterministic ranges must be finite")
    if np.any(lower_bound > upper_bound):
        raise ValueError("deterministic lower bounds cannot exceed upper bounds")
    if np.any(samples < lower_bound[:, None] - 1e-9) or np.any(
        samples > upper_bound[:, None] + 1e-9
    ):
        raise ValueError("paired samples exceed their deterministic ranges")

    means = samples.mean(axis=1)
    lower = np.empty(candidate_count, dtype=float)
    upper = np.empty(candidate_count, dtype=float)
    log_term = np.log(2.0 * candidate_count / delta)
    for candidate in range(candidate_count):
        if candidate == target_index:
            means[candidate] = lower[candidate] = upper[candidate] = 0.0
            continue
        width = upper_bound[candidate] - lower_bound[candidate]
        if interval_method == "hoeffding":
            radius = width * sqrt(log_term / (2.0 * sample_count))
        else:
            variance = float(np.var(samples[candidate], ddof=1))
            radius = sqrt(2.0 * variance * log_term / sample_count) + (
                7.0 * width * log_term / (3.0 * (sample_count - 1))
            )
        lower[candidate] = max(lower_bound[candidate], means[candidate] - radius)
        upper[candidate] = min(upper_bound[candidate], means[candidate] + radius)
    selected = int(np.argmin(upper))
    return DirectVarianceAudit(
        selected_index=selected,
        selected_behavior=np.asarray([selected]),
        lower=lower,
        upper=upper,
        empirical_differences=means,
        deterministic_lower_bounds=lower_bound,
        deterministic_upper_bounds=upper_bound,
        strictly_certified=bool(upper[selected] < 0.0),
        paired_samples=samples.copy(),
    )


def separate_second_moment_audit(
    candidate_second_moment_samples: np.ndarray,
    fallback_second_moment_samples: np.ndarray,
    candidate_lower_bounds: np.ndarray,
    candidate_upper_bounds: np.ndarray,
    fallback_bounds: tuple[float, float],
    *,
    target_index: int = 0,
    delta: float = 0.05,
) -> DirectVarianceAudit:
    """Comparator that bounds candidate and fallback second moments separately.

    It intentionally does not exploit the covariance of the two terms.  The
    result is valid but usually less powerful than ``finite_family_paired_audit``.
    """

    candidate = np.asarray(candidate_second_moment_samples, dtype=float)
    fallback = np.asarray(fallback_second_moment_samples, dtype=float)
    lower_bound = np.asarray(candidate_lower_bounds, dtype=float)
    upper_bound = np.asarray(candidate_upper_bounds, dtype=float)
    fallback_lower, fallback_upper = map(float, fallback_bounds)
    if candidate.ndim != 2 or candidate.shape[1] < 2:
        raise ValueError("candidate samples must have shape [M,N]")
    candidate_count, sample_count = candidate.shape
    if fallback.shape != (sample_count,) or lower_bound.shape != (
        candidate_count,
    ) or upper_bound.shape != (candidate_count,):
        raise ValueError("sample or bound shape mismatch")
    if not 0 <= target_index < candidate_count or not 0 < delta < 1:
        raise ValueError("invalid target_index or delta")
    if np.any(candidate < lower_bound[:, None] - 1e-9) or np.any(
        candidate > upper_bound[:, None] + 1e-9
    ) or np.any(fallback < fallback_lower - 1e-9) or np.any(
        fallback > fallback_upper + 1e-9
    ):
        raise ValueError("second-moment samples exceed deterministic bounds")
    log_term = np.log(4.0 * candidate_count / delta)

    def interval(samples: np.ndarray, low: np.ndarray, high: np.ndarray):
        means = samples.mean(axis=-1)
        variance = np.var(samples, axis=-1, ddof=1)
        radius = np.sqrt(2.0 * variance * log_term / sample_count) + (
            7.0 * (high - low) * log_term / (3.0 * (sample_count - 1))
        )
        return means, np.maximum(low, means - radius), np.minimum(high, means + radius)

    candidate_mean, candidate_lower, candidate_upper = interval(
        candidate, lower_bound, upper_bound
    )
    fallback_mean_array, fallback_lower_array, fallback_upper_array = interval(
        fallback[None, :],
        np.array([fallback_lower]),
        np.array([fallback_upper]),
    )
    means = candidate_mean - fallback_mean_array[0]
    lower = candidate_lower - fallback_upper_array[0]
    upper = candidate_upper - fallback_lower_array[0]
    means[target_index] = lower[target_index] = upper[target_index] = 0.0
    selected = int(np.argmin(upper))
    return DirectVarianceAudit(
        selected_index=selected,
        selected_behavior=np.asarray([selected]),
        lower=lower,
        upper=upper,
        empirical_differences=means,
        deterministic_lower_bounds=lower_bound - fallback_upper,
        deterministic_upper_bounds=upper_bound - fallback_lower,
        strictly_certified=bool(upper[selected] < 0.0),
    )


def direct_vector_quadratic_risk_audit(
    candidate_estimators: np.ndarray,
    fallback_estimators: np.ndarray,
    candidate_to_audit_density_ratios: np.ndarray,
    fallback_to_audit_density_ratio: np.ndarray,
    weight_matrix: np.ndarray,
    deterministic_lower_bounds: np.ndarray,
    deterministic_upper_bounds: np.ndarray,
    *,
    target_index: int = 0,
    delta: float = 0.05,
    interval_method: str = "empirical_bernstein",
) -> DirectVarianceAudit:
    """Certify weighted covariance risk for common-mean vector estimators.

    The paired row is ``(P_mu/P_eta) Z_mu^T W Z_mu`` minus the analogous
    fallback term.  For a fixed positive-semidefinite ``W`` and common mean
    vector, its expectation is ``tr(W(Cov_mu-Cov_pi))`` and also the difference
    in quadratic risk relative to every fixed reference vector.
    """

    candidates = np.asarray(candidate_estimators, dtype=float)
    fallback = np.asarray(fallback_estimators, dtype=float)
    candidate_ratio = np.asarray(candidate_to_audit_density_ratios, dtype=float)
    fallback_ratio = np.asarray(fallback_to_audit_density_ratio, dtype=float)
    weight = np.asarray(weight_matrix, dtype=float)
    if candidates.ndim != 3 or fallback.ndim != 2:
        raise ValueError("estimators must have shapes [M,N,d] and [N,d]")
    candidate_count, sample_count, dimension = candidates.shape
    if fallback.shape != (sample_count, dimension):
        raise ValueError("fallback estimator shape mismatch")
    if candidate_ratio.shape != (candidate_count, sample_count) or fallback_ratio.shape != (
        sample_count,
    ):
        raise ValueError("density-ratio shape mismatch")
    if weight.shape != (dimension, dimension) or not np.allclose(weight, weight.T):
        raise ValueError("weight_matrix must be symmetric with shape [d,d]")
    if np.min(np.linalg.eigvalsh(weight)) < -1e-10:
        raise ValueError("weight_matrix must be positive semidefinite")
    if np.any(candidate_ratio < 0) or np.any(fallback_ratio < 0):
        raise ValueError("density ratios must be nonnegative")
    candidate_norms = np.einsum("mni,ij,mnj->mn", candidates, weight, candidates)
    fallback_norms = np.einsum("ni,ij,nj->n", fallback, weight, fallback)
    paired = candidate_ratio * candidate_norms - fallback_ratio[None, :] * fallback_norms
    return finite_family_paired_audit(
        paired,
        deterministic_lower_bounds,
        deterministic_upper_bounds,
        target_index=target_index,
        delta=delta,
        interval_method=interval_method,
    )


def hoeffding_strict_power_sample_bound(
    range_width: float,
    variance_gap: float,
    candidate_count: int,
    *,
    delta: float = 0.05,
) -> int:
    """Smallest integer meeting a sufficient strict-certification power bound.

    For a frozen candidate whose true paired difference is at most
    ``-variance_gap`` and whose audit variable has range width
    ``range_width``, simultaneous two-sided Hoeffding intervals certify some
    candidate strictly with probability at least ``1-delta`` whenever

        n > 2 * range_width**2 * log(2*candidate_count/delta) / variance_gap**2.

    The returned value is the smallest integer strictly above that threshold
    (and at least two, matching the direct-audit interface).
    """

    if not np.isfinite(range_width) or range_width < 0:
        raise ValueError("range_width must be finite and nonnegative")
    if not np.isfinite(variance_gap) or variance_gap <= 0:
        raise ValueError("variance_gap must be finite and positive")
    if candidate_count < 1 or int(candidate_count) != candidate_count:
        raise ValueError("candidate_count must be a positive integer")
    if not 0 < delta < 1:
        raise ValueError("delta must lie in (0,1)")
    threshold = (
        2.0
        * range_width**2
        * log(2.0 * int(candidate_count) / delta)
        / variance_gap**2
    )
    return max(2, floor(threshold) + 1)


def anytime_empirical_bernstein_audit(
    paired_samples: np.ndarray,
    deterministic_lower_bounds: np.ndarray,
    deterministic_upper_bounds: np.ndarray,
    *,
    delta: float = 0.05,
    minimum_samples: int = 2,
) -> AnytimeVarianceAudit:
    """Audit a frozen family at arbitrary stopping times by alpha spending.

    This is the time-uniform counterpart of Theorem 1 in the paper.  At time
    ``t`` and for each of ``M`` candidates, it applies the same fixed-time
    empirical-Bernstein interval with failure budget

        delta * 6 / (M * pi**2 * t**2).

    A union bound over every candidate and every positive integer time makes
    all intervals simultaneous with probability at least ``1-delta``.  The
    first time the smallest upper endpoint is negative is therefore a valid
    optional stopping rule.  Exact fallback rows have declared range [0, 0].
    """

    samples = np.asarray(paired_samples, dtype=float)
    lower_bound = np.asarray(deterministic_lower_bounds, dtype=float)
    upper_bound = np.asarray(deterministic_upper_bounds, dtype=float)
    if samples.ndim != 2 or samples.shape[0] < 1 or samples.shape[1] < 2:
        raise ValueError("paired_samples must have shape [M,N] with N at least two")
    candidate_count, sample_count = samples.shape
    if lower_bound.shape != (candidate_count,) or upper_bound.shape != (candidate_count,):
        raise ValueError("deterministic ranges must have one entry per candidate")
    if not np.all(np.isfinite(samples)) or not np.all(np.isfinite(lower_bound)) or not np.all(
        np.isfinite(upper_bound)
    ):
        raise ValueError("samples and deterministic ranges must be finite")
    if np.any(lower_bound > upper_bound):
        raise ValueError("deterministic lower bounds cannot exceed upper bounds")
    if np.any(samples < lower_bound[:, None] - 1e-9) or np.any(
        samples > upper_bound[:, None] + 1e-9
    ):
        raise ValueError("paired samples exceed their deterministic ranges")
    if not 0 < delta < 1 or minimum_samples < 2 or minimum_samples > sample_count:
        raise ValueError("invalid delta or minimum sample size")

    cumulative = np.cumsum(samples, axis=1)
    cumulative_squares = np.cumsum(samples**2, axis=1)
    exact = (lower_bound == 0.0) & (upper_bound == 0.0)
    last_lower = np.zeros(candidate_count, dtype=float)
    last_upper = np.zeros(candidate_count, dtype=float)
    last_means = np.zeros(candidate_count, dtype=float)
    last_selected = int(np.flatnonzero(exact)[0]) if np.any(exact) else 0
    for sample_size in range(minimum_samples, sample_count + 1):
        means = cumulative[:, sample_size - 1] / sample_size
        variance = np.maximum(
            0.0,
            (
                cumulative_squares[:, sample_size - 1]
                - cumulative[:, sample_size - 1] ** 2 / sample_size
            )
            / (sample_size - 1),
        )
        # The fixed-time one-sided empirical-Bernstein upper bound uses
        # log(2/alpha); only this upper endpoint drives optional stopping.
        alpha = delta * 6.0 / (candidate_count * np.pi**2 * sample_size**2)
        log_term = np.log(2.0 / alpha)
        width = upper_bound - lower_bound
        radius = np.sqrt(2.0 * variance * log_term / sample_size) + (
            7.0 * width * log_term / (3.0 * (sample_size - 1))
        )
        lower = np.maximum(lower_bound, means - radius)
        upper = np.minimum(upper_bound, means + radius)
        means[exact] = 0.0
        lower[exact] = 0.0
        upper[exact] = 0.0
        selected = int(np.argmin(upper))
        last_lower, last_upper, last_means, last_selected = lower, upper, means, selected
        if upper[selected] < 0.0:
            return AnytimeVarianceAudit(
                stopping_sample_size=sample_size,
                selected_index=selected,
                lower=lower,
                upper=upper,
                empirical_differences=means,
                strictly_certified=True,
            )
    return AnytimeVarianceAudit(
        stopping_sample_size=None,
        selected_index=last_selected,
        lower=last_lower,
        upper=last_upper,
        empirical_differences=last_means,
        strictly_certified=False,
    )


def anytime_betting_audit(
    paired_samples: np.ndarray,
    deterministic_lower_bounds: np.ndarray,
    deterministic_upper_bounds: np.ndarray,
    *,
    delta: float = 0.05,
    minimum_samples: int = 2,
) -> BettingVarianceAudit:
    """Time-uniform family-wise no-harm test using predictable betting.

    Each nonexact row is normalized to ``X in [0,1]`` and tests the composite
    null ``E[D] >= 0`` (equivalently ``E[X] >= m0``).  A predictable negative
    bet makes ``prod(1+lambda_t(X_t-m0))`` a nonnegative supermartingale under
    that null. Ville's inequality and a union bound over the frozen family make
    threshold ``M/delta`` valid at arbitrary stopping times.  The procedure is
    the boundary inversion of a one-sided betting confidence sequence.
    """

    samples = np.asarray(paired_samples, dtype=float)
    lower = np.asarray(deterministic_lower_bounds, dtype=float)
    upper = np.asarray(deterministic_upper_bounds, dtype=float)
    if samples.ndim != 2 or samples.shape[0] < 1 or samples.shape[1] < 2:
        raise ValueError("paired_samples must have shape [M,N]")
    candidate_count, sample_count = samples.shape
    if lower.shape != (candidate_count,) or upper.shape != (candidate_count,):
        raise ValueError("deterministic ranges must have one entry per candidate")
    if np.any(lower > upper) or np.any(samples < lower[:, None] - 1e-9) or np.any(
        samples > upper[:, None] + 1e-9
    ):
        raise ValueError("invalid deterministic ranges or samples")
    if not 0 < delta < 1 or not 2 <= minimum_samples <= sample_count:
        raise ValueError("invalid delta or minimum_samples")

    exact = np.isclose(lower, 0.0) & np.isclose(upper, 0.0)
    widths = upper - lower
    active = ~exact & (lower < 0.0) & (upper >= 0.0)
    normalized = np.zeros_like(samples)
    boundary = np.zeros(candidate_count)
    normalized[active] = (samples[active] - lower[active, None]) / widths[active, None]
    boundary[active] = -lower[active] / widths[active]
    log_wealth = np.zeros(candidate_count)
    cumulative = np.zeros(candidate_count)
    cumulative_squares = np.zeros(candidate_count)
    threshold = log(candidate_count / delta)
    last_means = np.zeros(candidate_count)
    fallback = int(np.flatnonzero(exact)[0]) if np.any(exact) else 0
    for time in range(1, sample_count + 1):
        observation = normalized[:, time - 1]
        if time == 1:
            past_mean = boundary.copy()
            past_variance = np.full(candidate_count, 0.25)
        else:
            past_mean = cumulative / (time - 1)
            past_variance = np.maximum(
                1.0 / time,
                (
                    cumulative_squares
                    - cumulative**2 / (time - 1)
                )
                / max(1, time - 2),
            )
        gap = np.maximum(0.0, boundary - past_mean)
        magnitude = np.zeros(candidate_count)
        magnitude[active] = np.minimum(
            0.5 / np.maximum(1e-12, 1.0 - boundary[active]),
            gap[active]
            / np.maximum(
                1e-12,
                past_variance[active] + gap[active] * (1.0 - boundary[active]),
            ),
        )
        bet = -magnitude
        factor = 1.0 + bet * (observation - boundary)
        if np.any(factor[active] <= 0.0):
            raise AssertionError("betting factor lost nonnegativity")
        log_wealth[active] += np.log(factor[active])
        cumulative += observation
        cumulative_squares += observation**2
        last_means = samples[:, :time].mean(axis=1)
        if time >= minimum_samples:
            eligible = np.flatnonzero(active & (log_wealth >= threshold))
            if eligible.size:
                selected = int(eligible[np.argmax(log_wealth[eligible])])
                return BettingVarianceAudit(
                    stopping_sample_size=time,
                    selected_index=selected,
                    log_e_values=log_wealth.copy(),
                    empirical_differences=last_means.copy(),
                    strictly_certified=True,
                )
    return BettingVarianceAudit(
        stopping_sample_size=None,
        selected_index=fallback,
        log_e_values=log_wealth,
        empirical_differences=last_means,
        strictly_certified=False,
    )


def budget_aware_variance_audit(
    candidate_second_moment_samples: np.ndarray,
    fallback_second_moment_samples: np.ndarray,
    common_mean_samples: np.ndarray,
    candidate_second_moment_bounds: tuple[np.ndarray, np.ndarray],
    fallback_second_moment_bounds: tuple[float, float],
    common_mean_bounds: tuple[float, float],
    *,
    audit_budget: int,
    deployment_budget: int,
    delta: float = 0.05,
) -> BudgetAwareAudit:
    """Certify that discarding audit data pays at a declared deployment budget.

    Audit observations must be reusable on-policy fallback observations.  The
    decision compares ``Var_mu/deployment_budget`` with
    ``Var_pi/(audit_budget+deployment_budget)``.  A simultaneous bound covers
    ``(A+N) E[Z_mu^2] - N E[Z_pi^2]`` and a separate common-mean interval
    supplies a lower bound on ``A v^2``.  A negative upper endpoint therefore
    certifies lower total estimator variance, not merely a plug-in break-even.
    """

    candidate = np.asarray(candidate_second_moment_samples, dtype=float)
    fallback = np.asarray(fallback_second_moment_samples, dtype=float)
    mean_samples = np.asarray(common_mean_samples, dtype=float)
    candidate_lower = np.asarray(candidate_second_moment_bounds[0], dtype=float)
    candidate_upper = np.asarray(candidate_second_moment_bounds[1], dtype=float)
    fallback_lower, fallback_upper = map(float, fallback_second_moment_bounds)
    mean_lower, mean_upper = map(float, common_mean_bounds)
    if candidate.ndim != 2 or candidate.shape[1] < 2:
        raise ValueError("candidate samples must have shape [M,A]")
    candidate_count, sample_count = candidate.shape
    if fallback.shape != (sample_count,) or mean_samples.shape != (sample_count,):
        raise ValueError("fallback and mean samples must match audit size")
    if audit_budget != sample_count or audit_budget < 2 or deployment_budget < 1:
        raise ValueError("audit_budget must match samples and deployment_budget be positive")
    if candidate_lower.shape != (candidate_count,) or candidate_upper.shape != (
        candidate_count,
    ):
        raise ValueError("candidate bounds must have one entry per candidate")
    if not 0 < delta < 1 or mean_lower > mean_upper or fallback_lower > fallback_upper:
        raise ValueError("invalid confidence level or deterministic bounds")
    if np.any(candidate_lower > candidate_upper):
        raise ValueError("invalid candidate second-moment bounds")
    if np.any(candidate < candidate_lower[:, None] - 1e-9) or np.any(
        candidate > candidate_upper[:, None] + 1e-9
    ) or np.any(fallback < fallback_lower - 1e-9) or np.any(
        fallback > fallback_upper + 1e-9
    ) or np.any(mean_samples < mean_lower - 1e-9) or np.any(
        mean_samples > mean_upper + 1e-9
    ):
        raise ValueError("samples exceed deterministic bounds")

    transformed = (
        (audit_budget + deployment_budget) * candidate
        - deployment_budget * fallback[None, :]
    )
    transformed_lower = (
        (audit_budget + deployment_budget) * candidate_lower
        - deployment_budget * fallback_upper
    )
    transformed_upper = (
        (audit_budget + deployment_budget) * candidate_upper
        - deployment_budget * fallback_lower
    )
    log_term = np.log(4.0 * candidate_count / delta)
    transformed_mean = transformed.mean(axis=1)
    transformed_radius = np.sqrt(
        2.0 * np.var(transformed, axis=1, ddof=1) * log_term / sample_count
    ) + 7.0 * (transformed_upper - transformed_lower) * log_term / (
        3.0 * (sample_count - 1)
    )
    transformed_upper_confidence = np.minimum(
        transformed_upper, transformed_mean + transformed_radius
    )

    # q(I_v) needs a genuinely two-sided interval for an unknown-sign mean.
    # The mean interval receives delta/2, so each tail receives delta/4.
    mean_log = np.log(8.0 / delta)
    mean_radius = np.sqrt(
        2.0 * float(np.var(mean_samples, ddof=1)) * mean_log / sample_count
    ) + 7.0 * (mean_upper - mean_lower) * mean_log / (3.0 * (sample_count - 1))
    empirical_mean = float(np.mean(mean_samples))
    mean_interval = (
        max(mean_lower, empirical_mean - mean_radius),
        min(mean_upper, empirical_mean + mean_radius),
    )
    interval_low, interval_high = mean_interval
    minimum_mean_square = (
        0.0
        if interval_low <= 0.0 <= interval_high
        else min(interval_low**2, interval_high**2)
    )
    empirical_difference = transformed_mean - audit_budget * empirical_mean**2
    upper_difference = transformed_upper_confidence - audit_budget * minimum_mean_square
    selected = int(np.argmin(upper_difference))
    certified = bool(upper_difference[selected] < 0.0)
    return BudgetAwareAudit(
        selected_index=selected if certified else None,
        upper_total_variance_differences=upper_difference,
        empirical_total_variance_differences=empirical_difference,
        common_mean_interval=mean_interval,
        strictly_certified=certified,
    )


def ridge_prediction_noise_variance(
    train_features: np.ndarray,
    evaluation_features: np.ndarray,
    conditional_variances: np.ndarray,
    *,
    ridge_penalty: float = 0.0,
) -> float:
    """Exact fixed-design prediction variance caused by independent label noise.

    If ``A = X.T @ X + ridge_penalty * I`` and a ridge estimator is fit to
    independent labels with conditional noise variances ``v_i``, its
    coefficient covariance conditional on ``X`` is

        A^-1 X.T diag(v) X A^-1.

    This function averages the induced prediction variance over the rows of
    ``evaluation_features``. It isolates label/action noise and does not include
    approximation error or randomness in the state design.
    """

    train = np.asarray(train_features, dtype=float)
    evaluation = np.asarray(evaluation_features, dtype=float)
    variances = np.asarray(conditional_variances, dtype=float)
    if train.ndim != 2 or evaluation.ndim != 2 or train.shape[1] != evaluation.shape[1]:
        raise ValueError("feature matrices must be two-dimensional with matching columns")
    if train.shape[0] < 1 or evaluation.shape[0] < 1 or variances.shape != (train.shape[0],):
        raise ValueError("conditional_variances must match nonempty training rows")
    if not np.all(np.isfinite(train)) or not np.all(np.isfinite(evaluation)):
        raise ValueError("features must be finite")
    if not np.all(np.isfinite(variances)) or np.any(variances < -1e-12):
        raise ValueError("conditional variances must be finite and nonnegative")
    if not np.isfinite(ridge_penalty) or ridge_penalty < 0:
        raise ValueError("ridge_penalty must be finite and nonnegative")
    variances = np.maximum(variances, 0.0)
    gram = train.T @ train + ridge_penalty * np.eye(train.shape[1])
    influence = np.linalg.solve(gram, train.T)
    covariance = (influence * variances[None, :]) @ influence.T
    evaluation_gram = evaluation.T @ evaluation / evaluation.shape[0]
    result = float(np.trace(evaluation_gram @ covariance))
    return max(0.0, result)


def rare_event_verification_instance(
    horizon: int, *, alpha: float = 0.05, beta: float = 0.20
) -> RareEventVerificationInstance:
    """Candidate-aware two-world lower-bound instance.

    The target and proposal are fixed before the auditor acts.  On half of the
    ``2**H`` paths the proposal has mass ``q(1+epsilon)`` and on the other half
    ``q(1-epsilon)``, with ``epsilon=q``.  Even after seeing both policies, any
    fixed audit logger gives some overweighted path mass at most ``2q``.  Making
    that path's return two rather than one flips the variance ordering.

    ``sample_lower_bound`` is for iid sampling from any candidate-aware fixed
    audit logger. ``adaptive_sample_lower_bound`` is the Yao/averaging bound
    for auditors that adapt their path choices across episodes.
    """

    if horizon < 2 or not 0 < alpha < 1 or not 0 < beta < 1 or alpha + beta >= 1:
        raise ValueError("require H>=2 and alpha,beta>0 with alpha+beta<1")
    q = 2.0 ** (-horizon)
    epsilon = q
    p = q * (1.0 + epsilon)
    worse = epsilon**2 / (1.0 - epsilon**2)
    rare_return = 2.0
    better = worse - 3.0 * q * epsilon / (1.0 + epsilon)
    audit_probability_upper = 2.0 * q
    lower_bound = int(
        np.ceil(np.log(alpha + beta) / np.log(1.0 - audit_probability_upper))
    )
    adaptive_lower_bound = int(np.ceil((1.0 - alpha - beta) / (2.0 * q)))
    return RareEventVerificationInstance(
        horizon=horizon,
        target_rare_probability=q,
        proposal_rare_probability=p,
        audit_rare_probability_upper=audit_probability_upper,
        proposal_epsilon=epsilon,
        worse_world_difference=worse,
        better_world_difference=better,
        rare_return_better_world=rare_return,
        sample_lower_bound=lower_bound,
        adaptive_sample_lower_bound=adaptive_lower_bound,
    )


def tabular_pdis_moments(
    target_policy: np.ndarray,
    behavior_policy: np.ndarray,
    transition: np.ndarray,
    reward: np.ndarray,
    *,
    gamma: float = 1.0,
    terminal_value: np.ndarray | None = None,
) -> TabularMomentRecursion:
    """Exact finite-horizon PDIS moments for deterministic transition rewards.

    Shapes are ``target_policy, behavior_policy: [H,S,A]``,
    ``transition: [H,S,A,S]``, and ``reward: [H,S,A,S]``.  The PDIS recursion
    is ``Z_t = rho_t (R_t + gamma Z_{t+1})``.  This routine is an exact theorem
    test bed; it is not an estimator and accesses the transition model.
    """

    pi = np.asarray(target_policy, dtype=float)
    mu = np.asarray(behavior_policy, dtype=float)
    kernel = np.asarray(transition, dtype=float)
    rew = np.asarray(reward, dtype=float)
    if pi.ndim != 3 or mu.shape != pi.shape:
        raise ValueError("target and behavior policies must have shape [H,S,A]")
    horizon, state_count, action_count = pi.shape
    if kernel.shape != (horizon, state_count, action_count, state_count):
        raise ValueError("transition must have shape [H,S,A,S]")
    if rew.shape != kernel.shape:
        raise ValueError("reward must have shape [H,S,A,S]")
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must lie in [0,1]")
    if np.any(pi < 0) or np.any(mu < 0) or np.any(kernel < 0):
        raise ValueError("policies and transitions must be nonnegative")
    if not np.allclose(pi.sum(axis=-1), 1) or not np.allclose(mu.sum(axis=-1), 1):
        raise ValueError("policies must be normalized")
    if not np.allclose(kernel.sum(axis=-1), 1):
        raise ValueError("transition rows must be normalized")
    if np.any((pi > 0) & (mu <= 0)):
        raise ValueError("behavior policy must cover the target policy")

    if terminal_value is None:
        terminal = np.zeros(state_count, dtype=float)
    else:
        terminal = np.asarray(terminal_value, dtype=float)
        if terminal.shape != (state_count,) or not np.all(np.isfinite(terminal)):
            raise ValueError("terminal_value must be a finite vector with one entry per state")
    value = np.zeros((horizon + 1, state_count), dtype=float)
    second = np.zeros((horizon + 1, state_count), dtype=float)
    value[horizon] = terminal
    second[horizon] = terminal**2
    continuation = np.zeros((horizon, state_count, action_count), dtype=float)
    for stage in range(horizon - 1, -1, -1):
        next_value = value[stage + 1]
        next_second = second[stage + 1]
        conditional_mean = np.sum(
            kernel[stage] * (rew[stage] + gamma * next_value[None, None, :]), axis=-1
        )
        continuation[stage] = np.sum(
            kernel[stage]
            * (
                rew[stage] ** 2
                + 2.0 * gamma * rew[stage] * next_value[None, None, :]
                + gamma**2 * next_second[None, None, :]
            ),
            axis=-1,
        )
        value[stage] = np.sum(pi[stage] * conditional_mean, axis=-1)
        second[stage] = np.sum(
            pi[stage] ** 2 * continuation[stage] / mu[stage], axis=-1
        )
    return TabularMomentRecursion(value, second, continuation)


def tabular_baseline_pdis_moments(
    target_policy: np.ndarray,
    behavior_policy: np.ndarray,
    transition: np.ndarray,
    reward: np.ndarray,
    baseline: np.ndarray,
    *,
    gamma: float = 1.0,
) -> TabularMomentRecursion:
    """Exact moments of per-decision IS with an action-dependent baseline.

    This implements Eq. (1) of Liu, Chen, and Zhang (ICLR 2025):

    ``Z_t = rho_t (R_t + gamma Z_{t+1} - b_t(S_t,A_t)) + bbar_t(S_t)``.

    The baseline can be arbitrary and misspecified.  Coverage of ``pi`` by
    ``mu`` makes the conditional mean equal to the target-policy value, while
    the second moment depends on both the behavior and the frozen baseline.
    """

    pi = np.asarray(target_policy, dtype=float)
    mu = np.asarray(behavior_policy, dtype=float)
    kernel = np.asarray(transition, dtype=float)
    rew = np.asarray(reward, dtype=float)
    base = np.asarray(baseline, dtype=float)
    if pi.ndim != 3 or mu.shape != pi.shape or base.shape != pi.shape:
        raise ValueError("target, behavior, and baseline must have shape [H,S,A]")
    horizon, state_count, action_count = pi.shape
    expected_shape = (horizon, state_count, action_count, state_count)
    if kernel.shape != expected_shape or rew.shape != expected_shape:
        raise ValueError("transition and reward must have shape [H,S,A,S]")
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must lie in [0,1]")
    if not np.all(np.isfinite(base)) or not np.all(np.isfinite(rew)):
        raise ValueError("baseline and reward must be finite")
    if np.any(pi < 0) or np.any(mu < 0) or np.any(kernel < 0):
        raise ValueError("policies and transitions must be nonnegative")
    if not np.allclose(pi.sum(axis=-1), 1) or not np.allclose(mu.sum(axis=-1), 1):
        raise ValueError("policies must be normalized")
    if not np.allclose(kernel.sum(axis=-1), 1):
        raise ValueError("transition rows must be normalized")
    if np.any((pi > 0) & (mu <= 0)):
        raise ValueError("behavior policy must cover the target policy")

    value = np.zeros((horizon + 1, state_count), dtype=float)
    second = np.zeros((horizon + 1, state_count), dtype=float)
    conditional_x_second = np.zeros((horizon, state_count, action_count), dtype=float)
    for stage in range(horizon - 1, -1, -1):
        next_value = value[stage + 1]
        next_second = second[stage + 1]
        centered_reward = rew[stage] - base[stage, :, :, None]
        conditional_x_mean = np.sum(
            kernel[stage]
            * (centered_reward + gamma * next_value[None, None, :]),
            axis=-1,
        )
        conditional_x_second[stage] = np.sum(
            kernel[stage]
            * (
                centered_reward**2
                + 2.0 * gamma * centered_reward * next_value[None, None, :]
                + gamma**2 * next_second[None, None, :]
            ),
            axis=-1,
        )
        baseline_mean = np.sum(pi[stage] * base[stage], axis=-1)
        ratio = pi[stage] / mu[stage]
        value[stage] = np.sum(
            mu[stage] * ratio * conditional_x_mean, axis=-1
        ) + baseline_mean
        second[stage] = np.sum(
            mu[stage]
            * (
                ratio**2 * conditional_x_second[stage]
                + 2.0 * ratio * baseline_mean[:, None] * conditional_x_mean
                + baseline_mean[:, None] ** 2
            ),
            axis=-1,
        )
    return TabularMomentRecursion(value, second, conditional_x_second)


def tabular_doubly_optimal_design(
    target_policy: np.ndarray,
    transition: np.ndarray,
    reward: np.ndarray,
    *,
    gamma: float = 1.0,
    target_mixture: float = 0.02,
) -> TabularDoublyOptimalDesign:
    """Fit the tabular closed-form DOpt proposal from a declared model.

    The fitted model may be an empirical offline-data model.  ``target_mixture``
    keeps full target support and makes likelihood-ratio audit bounds finite;
    zero recovers the paper's unregularized proposal wherever its scores are
    nonzero.  This routine does not itself certify that the learned proposal is
    better under the true environment.
    """

    pi = np.asarray(target_policy, dtype=float)
    kernel = np.asarray(transition, dtype=float)
    rew = np.asarray(reward, dtype=float)
    if pi.ndim != 3:
        raise ValueError("target_policy must have shape [H,S,A]")
    horizon, state_count, action_count = pi.shape
    expected_shape = (horizon, state_count, action_count, state_count)
    if kernel.shape != expected_shape or rew.shape != expected_shape:
        raise ValueError("transition and reward must have shape [H,S,A,S]")
    if not 0 <= gamma <= 1 or not 0 <= target_mixture < 1:
        raise ValueError("invalid gamma or target_mixture")
    if np.any(pi < 0) or np.any(kernel < 0) or not np.allclose(pi.sum(axis=-1), 1):
        raise ValueError("invalid target policy or transition")
    if not np.allclose(kernel.sum(axis=-1), 1) or not np.all(np.isfinite(rew)):
        raise ValueError("invalid transition or reward")

    value = np.zeros((horizon + 1, state_count), dtype=float)
    baseline = np.zeros_like(pi)
    for stage in range(horizon - 1, -1, -1):
        baseline[stage] = np.sum(
            kernel[stage]
            * (rew[stage] + gamma * value[stage + 1][None, None, :]),
            axis=-1,
        )
        value[stage] = np.sum(pi[stage] * baseline[stage], axis=-1)

    behavior = np.empty_like(pi)
    uncertainty = np.zeros_like(pi)
    for stage in range(horizon - 1, -1, -1):
        if stage < horizon - 1:
            next_value = value[stage + 1]
            next_mean = np.sum(kernel[stage] * next_value[None, None, :], axis=-1)
            next_square_mean = np.sum(
                kernel[stage] * next_value[None, None, :] ** 2, axis=-1
            )
            transition_variance = np.maximum(
                0.0, next_square_mean - next_mean**2
            )
            transported_terms = np.divide(
                pi[stage + 1] ** 2 * uncertainty[stage + 1],
                behavior[stage + 1],
                out=np.zeros_like(uncertainty[stage + 1]),
                where=behavior[stage + 1] > 0,
            )
            next_transport = np.sum(transported_terms, axis=-1)
            uncertainty[stage] = gamma**2 * (
                transition_variance
                + np.sum(kernel[stage] * next_transport[None, None, :], axis=-1)
            )
        scores = pi[stage] * np.sqrt(np.maximum(uncertainty[stage], 0.0))
        score_sum = scores.sum(axis=-1, keepdims=True)
        raw = np.divide(
            scores,
            score_sum,
            out=np.full_like(scores, 1.0 / action_count),
            where=score_sum > 0,
        )
        behavior[stage] = (1.0 - target_mixture) * raw + target_mixture * pi[stage]
    return TabularDoublyOptimalDesign(behavior, baseline, uncertainty, value)


def baseline_pdis_structural_ranges(
    target_policy: np.ndarray,
    candidate_behaviors: np.ndarray,
    baseline: np.ndarray,
    transition_support: np.ndarray,
    reward: np.ndarray,
    initial_state_support: np.ndarray,
    *,
    audit_policy: np.ndarray | None = None,
    gamma: float = 1.0,
    raw_on_policy_fallback: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Enumerate exact paired-variable ranges from known finite support.

    Only transition *support* and deterministic reward labels are used, not
    transition probabilities.  The result can therefore be frozen as a
    structural range before an audit even when the transition law is unknown.
    Runtime is exponential in the declared horizon and is intended for small
    controlled or tabular diagnostics.
    """

    pi = np.asarray(target_policy, dtype=float)
    family = np.asarray(candidate_behaviors, dtype=float)
    base = np.asarray(baseline, dtype=float)
    support = np.asarray(transition_support, dtype=bool)
    rew = np.asarray(reward, dtype=float)
    initial = np.asarray(initial_state_support, dtype=bool)
    eta = pi if audit_policy is None else np.asarray(audit_policy, dtype=float)
    if pi.ndim != 3 or family.ndim != 4 or family.shape[1:] != pi.shape:
        raise ValueError("policy shapes must be [H,S,A] and [M,H,S,A]")
    horizon, state_count, action_count = pi.shape
    expected = (horizon, state_count, action_count, state_count)
    if base.shape != pi.shape or support.shape != expected or rew.shape != expected:
        raise ValueError("baseline/support/reward shapes do not match policies")
    if eta.shape != pi.shape or initial.shape != (state_count,) or not np.any(initial):
        raise ValueError("invalid audit policy or initial-state support")
    if not 0 <= gamma <= 1 or not np.all(np.isfinite(rew)) or not np.all(np.isfinite(base)):
        raise ValueError("invalid gamma, rewards, or baseline")
    if np.any((family > 0) & (eta[None, ...] <= 0)) or np.any(
        (pi > 0) & (eta <= 0)
    ) or np.any((pi[None, ...] > 0) & (family <= 0)):
        raise ValueError("policies lack required support")

    paths: list[tuple[list[int], list[int], list[float]]] = []

    def extend(states: list[int], actions: list[int], rewards: list[float], stage: int) -> None:
        if stage == horizon:
            paths.append((states.copy(), actions.copy(), rewards.copy()))
            return
        state = states[-1]
        for action in range(action_count):
            if eta[stage, state, action] <= 0:
                continue
            for next_state in np.flatnonzero(support[stage, state, action]):
                states.append(int(next_state))
                actions.append(action)
                rewards.append(float(rew[stage, state, action, next_state]))
                extend(states, actions, rewards, stage + 1)
                rewards.pop()
                actions.pop()
                states.pop()

    for state in np.flatnonzero(initial):
        extend([int(state)], [], [], 0)
    if not paths:
        raise ValueError("declared support contains no complete audit path")

    values = np.empty((family.shape[0], len(paths)), dtype=float)
    for path_index, (states, actions, rewards) in enumerate(paths):
        target_estimate = 0.0
        for stage in range(horizon - 1, -1, -1):
            state, action = states[stage], actions[stage]
            if raw_on_policy_fallback:
                target_estimate = rewards[stage] + gamma * target_estimate
            else:
                baseline_mean = float(np.dot(pi[stage, state], base[stage, state]))
                target_estimate = (
                    rewards[stage]
                    + gamma * target_estimate
                    - base[stage, state, action]
                    + baseline_mean
                )
        target_likelihood = 1.0
        for stage in range(horizon):
            state, action = states[stage], actions[stage]
            target_likelihood *= pi[stage, state, action] / eta[stage, state, action]
        for candidate, mu in enumerate(family):
            if raw_on_policy_fallback and candidate == 0:
                values[candidate, path_index] = 0.0
                continue
            estimate = 0.0
            for stage in range(horizon - 1, -1, -1):
                state, action = states[stage], actions[stage]
                baseline_mean = float(np.dot(pi[stage, state], base[stage, state]))
                ratio = pi[stage, state, action] / mu[stage, state, action]
                estimate = ratio * (
                    rewards[stage] + gamma * estimate - base[stage, state, action]
                ) + baseline_mean
            likelihood = 1.0
            for stage in range(horizon):
                state, action = states[stage], actions[stage]
                likelihood *= mu[stage, state, action] / eta[stage, state, action]
            values[candidate, path_index] = (
                likelihood * estimate**2 - target_likelihood * target_estimate**2
            )
    return values.min(axis=1), values.max(axis=1)


def exact_backward_certified_behavior(
    target_policy: np.ndarray,
    transition: np.ndarray,
    reward: np.ndarray,
    *,
    gamma: float = 1.0,
    grid_size: int = 2001,
) -> tuple[np.ndarray, TabularMomentRecursion]:
    """Oracle backward construction used to verify sequential composition.

    At each stage it computes the continuation-specific moment under behavior
    policies already fixed for later stages and applies a degenerate confidence
    box ``[g,g]``.  Real algorithms must replace that oracle box with an
    independently valid interval; this routine proves only the algebraic gate.
    """

    pi = np.asarray(target_policy, dtype=float)
    behavior = pi.copy()
    horizon, state_count, _ = pi.shape
    for stage in range(horizon - 1, -1, -1):
        recursion = tabular_pdis_moments(pi, behavior, transition, reward, gamma=gamma)
        g = recursion.continuation_moment[stage]
        for state in range(state_count):
            behavior[stage, state] = certified_behavior(
                pi[stage, state], g[state], g[state], grid_size=grid_size
            ).behavior
    return behavior, tabular_pdis_moments(pi, behavior, transition, reward, gamma=gamma)


def _future_transport_bound(
    stage: int,
    target_policy: np.ndarray,
    pilot_policy: np.ndarray,
    continuation_behavior: np.ndarray,
    reward_bound: float,
    gamma: float,
) -> float:
    """Deterministic bound for the transported continuation-square variable."""

    horizon = target_policy.shape[0]
    likelihood_bound = 1.0
    cumulative_target_ratio = 1.0
    future_return_bound = 0.0
    for future in range(stage + 1, horizon):
        active_pilot = pilot_policy[future] > 0
        if np.any((continuation_behavior[future] > 0) & ~active_pilot):
            return float("inf")
        logger_ratio = np.divide(
            continuation_behavior[future],
            pilot_policy[future],
            out=np.zeros_like(continuation_behavior[future]),
            where=active_pilot,
        )
        likelihood_bound *= float(np.max(logger_ratio))
        active_behavior = continuation_behavior[future] > 0
        if np.any((target_policy[future] > 0) & ~active_behavior):
            return float("inf")
        target_ratio = np.divide(
            target_policy[future],
            continuation_behavior[future],
            out=np.zeros_like(target_policy[future]),
            where=active_behavior,
        )
        cumulative_target_ratio *= float(np.max(target_ratio))
        future_return_bound += gamma ** (future - stage - 1) * cumulative_target_ratio * reward_bound
    inside_bound = reward_bound + gamma * future_return_bound
    return likelihood_bound * inside_bound**2


def pilot_continuation_moment_box(
    states: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    *,
    stage: int,
    fold_indices: np.ndarray,
    target_policy: np.ndarray,
    pilot_policy: np.ndarray,
    continuation_behavior: np.ndarray,
    reward_bound: float,
    gamma: float,
    delta: float,
    simultaneous_functionals: int,
    interval_method: str = "empirical_bernstein",
) -> PilotMomentBox:
    """Estimate ``g_t^mu`` from an independent pilot-logger episode fold.

    Future trajectories are transported from the pilot logger to the frozen
    continuation logger.  The squared PDIS continuation is then averaged within
    the observed ``(state, action)`` cell.  Hoeffding radii use a deterministic
    bound, never a sample maximum.
    """

    states_v = np.asarray(states, dtype=int)
    actions_v = np.asarray(actions, dtype=int)
    rewards_v = np.asarray(rewards, dtype=float)
    pi = np.asarray(target_policy, dtype=float)
    eta = np.asarray(pilot_policy, dtype=float)
    mu = np.asarray(continuation_behavior, dtype=float)
    folds = np.asarray(fold_indices, dtype=int)
    if states_v.ndim != 2 or actions_v.ndim != 2 or rewards_v.shape != actions_v.shape:
        raise ValueError("states must be [N,H+1], actions and rewards [N,H]")
    episode_count, horizon = actions_v.shape
    if states_v.shape != (episode_count, horizon + 1):
        raise ValueError("states must contain H+1 states per episode")
    if not (pi.shape == eta.shape == mu.shape) or pi.ndim != 3 or pi.shape[0] != horizon:
        raise ValueError("policies must share shape [H,S,A]")
    if not 0 <= stage < horizon or not 0 < delta < 1 or simultaneous_functionals < 1:
        raise ValueError("invalid stage, delta, or simultaneous count")
    if reward_bound <= 0 or np.any(np.abs(rewards_v) > reward_bound + 1e-12):
        raise ValueError("reward_bound must deterministically bound absolute rewards")
    if np.any(folds < 0) or np.any(folds >= episode_count):
        raise ValueError("fold indices out of range")
    if np.any((pi > 0) & (mu <= 0)) or np.any((mu > 0) & (eta <= 0)):
        raise ValueError("pilot must cover continuation behavior, which must cover target")

    state_count, action_count = pi.shape[1:]
    bound = _future_transport_bound(stage, pi, eta, mu, reward_bound, gamma)
    if not np.isfinite(bound) or bound <= 0:
        raise ValueError("finite positive deterministic transport bound required")
    if interval_method not in {"hoeffding", "empirical_bernstein"}:
        raise ValueError("interval_method must be hoeffding or empirical_bernstein")
    totals = np.zeros((state_count, action_count), dtype=float)
    sums_of_squares = np.zeros((state_count, action_count), dtype=float)
    counts = np.zeros((state_count, action_count), dtype=int)
    for episode in folds:
        likelihood = 1.0
        future_pdis = 0.0
        cumulative_ratio = 1.0
        for future in range(stage + 1, horizon):
            s = states_v[episode, future]
            a = actions_v[episode, future]
            likelihood *= mu[future, s, a] / eta[future, s, a]
            cumulative_ratio *= pi[future, s, a] / mu[future, s, a]
            future_pdis += (
                gamma ** (future - stage - 1)
                * cumulative_ratio
                * rewards_v[episode, future]
            )
        value = likelihood * (rewards_v[episode, stage] + gamma * future_pdis) ** 2
        if value < -1e-12 or value > bound + 1e-9:
            raise AssertionError("transported moment exceeds deterministic bound")
        cell = (states_v[episode, stage], actions_v[episode, stage])
        totals[cell] += value
        sums_of_squares[cell] += value**2
        counts[cell] += 1
    means = np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)
    lower = np.zeros_like(means)
    upper = np.full_like(means, bound)
    observed = counts > 0
    radii = np.full_like(means, bound)
    if interval_method == "hoeffding":
        radii[observed] = bound * np.sqrt(
            np.log(2.0 * simultaneous_functionals / delta) / (2.0 * counts[observed])
        )
    else:
        repeated = counts >= 2
        sample_variance = np.zeros_like(means)
        sample_variance[repeated] = np.maximum(
            0.0,
            (
                sums_of_squares[repeated]
                - totals[repeated] ** 2 / counts[repeated]
            )
            / (counts[repeated] - 1),
        )
        log_term = np.log(2.0 * simultaneous_functionals / delta)
        radii[repeated] = np.sqrt(
            2.0 * sample_variance[repeated] * log_term / counts[repeated]
        ) + 7.0 * bound * log_term / (3.0 * (counts[repeated] - 1))
    lower[observed] = np.maximum(0.0, means[observed] - radii[observed])
    upper[observed] = np.minimum(bound, means[observed] + radii[observed])
    return PilotMomentBox(means, lower, upper, counts, bound)


def stagewise_certified_behavior_from_pilot(
    states: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    target_policy: np.ndarray,
    pilot_policy: np.ndarray,
    *,
    reward_bound: float,
    gamma: float = 1.0,
    delta: float = 0.05,
    grid_size: int = 401,
    interval_method: str = "empirical_bernstein",
) -> StagewiseCertifiedDesign:
    """Backward behavior design with disjoint episode folds by stage."""

    pi = np.asarray(target_policy, dtype=float)
    eta = np.asarray(pilot_policy, dtype=float)
    if pi.shape != eta.shape or pi.ndim != 3:
        raise ValueError("target and pilot policies must have shape [H,S,A]")
    horizon, state_count, _ = pi.shape
    episode_count = np.asarray(actions).shape[0]
    if episode_count < horizon:
        raise ValueError("at least one episode per stage fold is required")
    behavior = pi.copy()
    interpolations = np.zeros((horizon, state_count), dtype=float)
    strict = np.zeros((horizon, state_count), dtype=bool)
    boxes: list[PilotMomentBox | None] = [None] * horizon
    simultaneous = horizon * state_count * pi.shape[2]
    for stage in range(horizon - 1, -1, -1):
        fold = np.flatnonzero(np.arange(episode_count) % horizon == stage)
        box = pilot_continuation_moment_box(
            states,
            actions,
            rewards,
            stage=stage,
            fold_indices=fold,
            target_policy=pi,
            pilot_policy=eta,
            continuation_behavior=behavior,
            reward_bound=reward_bound,
            gamma=gamma,
            delta=delta,
            simultaneous_functionals=simultaneous,
            interval_method=interval_method,
        )
        boxes[stage] = box
        for state in range(state_count):
            result = certified_behavior(
                pi[stage, state], box.lower[state], box.upper[state], grid_size=grid_size
            )
            behavior[stage, state] = result.behavior
            interpolations[stage, state] = result.interpolation
            strict[stage, state] = result.strictly_certified
    return StagewiseCertifiedDesign(
        behavior=behavior,
        boxes=tuple(box for box in boxes if box is not None),
        interpolations=interpolations,
        strict_certificates=strict,
    )


def stagewise_plugin_behavior_from_pilot(
    states: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    target_policy: np.ndarray,
    pilot_policy: np.ndarray,
    *,
    reward_bound: float,
    gamma: float = 1.0,
    grid_size: int = 401,
) -> np.ndarray:
    """Uncertainty-ignoring backward plug-in comparator."""

    pi = np.asarray(target_policy, dtype=float)
    horizon, state_count, _ = pi.shape
    episode_count = np.asarray(actions).shape[0]
    behavior = pi.copy()
    simultaneous = horizon * state_count * pi.shape[2]
    for stage in range(horizon - 1, -1, -1):
        fold = np.flatnonzero(np.arange(episode_count) % horizon == stage)
        box = pilot_continuation_moment_box(
            states,
            actions,
            rewards,
            stage=stage,
            fold_indices=fold,
            target_policy=pi,
            pilot_policy=pilot_policy,
            continuation_behavior=behavior,
            reward_bound=reward_bound,
            gamma=gamma,
            delta=0.5,
            simultaneous_functionals=simultaneous,
            interval_method="hoeffding",
        )
        for state in range(state_count):
            if np.all(box.counts[state] > 0):
                behavior[stage, state] = variance_optimal_behavior(
                    pi[stage, state], box.mean[state], probability_floor=1e-6
                )
    return behavior


def interpolated_behavior_family(
    target_policy: np.ndarray,
    proposal_policy: np.ndarray,
    interpolations: Iterable[float],
) -> np.ndarray:
    """Construct a predeclared finite logger family containing the target."""

    pi = np.asarray(target_policy, dtype=float)
    proposal = np.asarray(proposal_policy, dtype=float)
    lambdas = np.asarray(tuple(interpolations), dtype=float)
    if pi.shape != proposal.shape or pi.ndim != 3:
        raise ValueError("target and proposal policies must have shape [H,S,A]")
    if lambdas.ndim != 1 or lambdas.size < 1 or np.any((lambdas < 0) | (lambdas > 1)):
        raise ValueError("interpolations must be a nonempty vector in [0,1]")
    if not np.any(np.isclose(lambdas, 0.0)):
        raise ValueError("the candidate family must include interpolation zero")
    family = (
        (1.0 - lambdas[:, None, None, None]) * pi[None, :, :, :]
        + lambdas[:, None, None, None] * proposal[None, :, :, :]
    )
    if np.any(family < 0) or not np.allclose(family.sum(axis=-1), 1):
        raise ValueError("candidate policies must be normalized and nonnegative")
    return family


def ratio_banded_behavior_family(
    target_probabilities: np.ndarray,
    proposal_probabilities: np.ndarray,
    interpolations: Iterable[float],
    *,
    ratio_cap: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a defensive contextual family with global density-ratio bounds.

    The proposal-to-target ratios are clipped to ``[1/c,c]`` and normalized.
    Normalization gives a conservative ratio band ``[1/c^2,c^2]``. Mixing the
    result with the target by declared interpolation values preserves explicit
    global lower and upper bounds, even for neural policies on unseen states.
    """

    pi = np.asarray(target_probabilities, dtype=float)
    proposal = np.asarray(proposal_probabilities, dtype=float)
    lambdas = np.asarray(tuple(interpolations), dtype=float)
    if pi.ndim != 2 or proposal.shape != pi.shape or pi.shape[1] < 2:
        raise ValueError("target and proposal must have shape [N,A]")
    if np.any(pi <= 0) or np.any(proposal < 0):
        raise ValueError("target must have full support and proposal must be nonnegative")
    if not np.allclose(pi.sum(axis=1), 1) or not np.allclose(proposal.sum(axis=1), 1):
        raise ValueError("probability rows must be normalized")
    if lambdas.ndim != 1 or lambdas.size < 1 or np.any((lambdas < 0) | (lambdas > 1)):
        raise ValueError("interpolations must be a nonempty vector in [0,1]")
    if not np.any(np.isclose(lambdas, 0.0)) or ratio_cap < 1:
        raise ValueError("family must include zero and ratio_cap must be at least one")
    clipped_ratio = np.clip(proposal / pi, 1.0 / ratio_cap, ratio_cap)
    banded = pi * clipped_ratio
    banded /= banded.sum(axis=1, keepdims=True)
    family = (
        (1.0 - lambdas[:, None, None]) * pi[None, :, :]
        + lambdas[:, None, None] * banded[None, :, :]
    )
    lower = 1.0 - lambdas + lambdas / ratio_cap**2
    upper = 1.0 - lambdas + lambdas * ratio_cap**2
    observed_ratio = family / pi[None, :, :]
    if np.any(observed_ratio < lower[:, None, None] - 1e-12) or np.any(
        observed_ratio > upper[:, None, None] + 1e-12
    ):
        raise AssertionError("constructed family violates declared density-ratio band")
    return family, lower, upper


def ratio_banded_shifted_gaussian_family(
    actions: np.ndarray,
    proposal_mean: float,
    interpolations: Iterable[float],
    *,
    ratio_cap: float,
    target_mean: float = 0.0,
    target_standard_deviation: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Construct normalized continuous-action candidates with global bounds.

    The target and raw proposal are one-dimensional Gaussians with a common
    declared standard deviation. Their raw density ratio is exponential-linear
    and unbounded. We clip that ratio to ``[1/c,c]`` *and analytically
    normalize it under the target density*. This yields a genuine proposal
    density, not clipped importance weights. Interpolation with the target
    supplies the frozen family used by Proposition 1 and Theorem 1.

    Returns target densities at ``actions``, candidate densities with shape
    ``[M,N]``, exact global lower/upper bounds on ``mu/pi``, and the analytic
    normalizer of the banded proposal.
    """

    action = np.asarray(actions, dtype=float)
    lambdas = np.asarray(tuple(interpolations), dtype=float)
    if action.ndim != 1 or not np.all(np.isfinite(action)):
        raise ValueError("actions must be a finite vector")
    if not np.isfinite(proposal_mean) or not np.isfinite(target_mean):
        raise ValueError("Gaussian means must be finite")
    if not np.isfinite(target_standard_deviation) or target_standard_deviation <= 0:
        raise ValueError("target_standard_deviation must be finite and positive")
    if ratio_cap < 1 or not np.isfinite(ratio_cap):
        raise ValueError("ratio_cap must be finite and at least one")
    if lambdas.ndim != 1 or lambdas.size < 1 or np.any((lambdas < 0) | (lambdas > 1)):
        raise ValueError("interpolations must be a nonempty vector in [0,1]")
    if not np.any(np.isclose(lambdas, 0.0)):
        raise ValueError("the candidate family must contain the target")

    standardized = (action - target_mean) / target_standard_deviation
    shift = (proposal_mean - target_mean) / target_standard_deviation
    cap_log = log(ratio_cap)
    if abs(shift) < 1e-14:
        normalizer = 1.0
        banded_ratio = np.ones_like(standardized)
    else:
        threshold_one = (-cap_log + 0.5 * shift**2) / shift
        threshold_two = (cap_log + 0.5 * shift**2) / shift
        lower_threshold = min(threshold_one, threshold_two)
        upper_threshold = max(threshold_one, threshold_two)

        def standard_normal_cdf(value: float) -> float:
            return 0.5 * (1.0 + erf(value / sqrt(2.0)))

        middle_mass = standard_normal_cdf(
            upper_threshold - shift
        ) - standard_normal_cdf(lower_threshold - shift)
        if shift > 0:
            normalizer = (
                standard_normal_cdf(lower_threshold) / ratio_cap
                + middle_mass
                + ratio_cap * (1.0 - standard_normal_cdf(upper_threshold))
            )
        else:
            normalizer = (
                ratio_cap * standard_normal_cdf(lower_threshold)
                + middle_mass
                + (1.0 - standard_normal_cdf(upper_threshold)) / ratio_cap
            )
        log_raw_ratio = shift * standardized - 0.5 * shift**2
        clipped_ratio = np.exp(np.clip(log_raw_ratio, -cap_log, cap_log))
        banded_ratio = clipped_ratio / normalizer

    target_density = np.exp(-0.5 * standardized**2) / (
        sqrt(2.0 * np.pi) * target_standard_deviation
    )
    candidate_ratio = (
        1.0 - lambdas[:, None] + lambdas[:, None] * banded_ratio[None, :]
    )
    candidate_density = target_density[None, :] * candidate_ratio
    banded_lower = 1.0 / (ratio_cap * normalizer)
    banded_upper = ratio_cap / normalizer
    lower = 1.0 - lambdas + lambdas * banded_lower
    upper = 1.0 - lambdas + lambdas * banded_upper
    if np.any(candidate_ratio < lower[:, None] - 1e-12) or np.any(
        candidate_ratio > upper[:, None] + 1e-12
    ):
        raise AssertionError("Gaussian family violates its global density-ratio band")
    return target_density, candidate_density, lower, upper, float(normalizer)


def direct_contextual_block1_audit(
    target_action_probability: np.ndarray,
    candidate_action_probabilities: np.ndarray,
    bootstrapped_targets: np.ndarray,
    density_ratio_lower: np.ndarray,
    density_ratio_upper: np.ndarray,
    *,
    target_bound: float,
    delta: float = 0.05,
    interval_method: str = "empirical_bernstein",
) -> DirectVarianceAudit:
    """Paired no-harm audit for contextual one-step targets sampled under pi.

    Inputs contain probabilities of the actions actually drawn under the frozen
    target policy. For candidate ``mu``, the audit variable is
    ``(pi(A|S)/mu(A|S)-1) Y^2``. Declared global bounds on ``mu/pi`` make the
    interval valid for neural policies without assuming an observed-state
    probability floor.
    """

    pi_action = np.asarray(target_action_probability, dtype=float)
    candidate_action = np.asarray(candidate_action_probabilities, dtype=float)
    targets = np.asarray(bootstrapped_targets, dtype=float)
    ratio_lower = np.asarray(density_ratio_lower, dtype=float)
    ratio_upper = np.asarray(density_ratio_upper, dtype=float)
    if pi_action.ndim != 1 or candidate_action.ndim != 2:
        raise ValueError("action probabilities must have shape [N] and [M,N]")
    candidate_count, sample_count = candidate_action.shape
    if pi_action.shape != (sample_count,) or targets.shape != (sample_count,):
        raise ValueError("sample dimensions do not match")
    if ratio_lower.shape != (candidate_count,) or ratio_upper.shape != (candidate_count,):
        raise ValueError("density-ratio bounds must have one entry per candidate")
    if sample_count < 2 or np.any(pi_action <= 0) or np.any(candidate_action <= 0):
        raise ValueError("too few samples or missing action support")
    if not 0 < delta < 1 or target_bound < 0 or np.any(np.abs(targets) > target_bound + 1e-12):
        raise ValueError("invalid delta or target bound")
    if np.any(ratio_lower <= 0) or np.any(ratio_lower > ratio_upper):
        raise ValueError("invalid density-ratio bounds")
    observed_ratio = candidate_action / pi_action[None, :]
    if np.any(observed_ratio < ratio_lower[:, None] - 1e-12) or np.any(
        observed_ratio > ratio_upper[:, None] + 1e-12
    ):
        raise ValueError("observed candidate ratios exceed declared global bounds")
    if interval_method not in {"hoeffding", "empirical_bernstein"}:
        raise ValueError("unknown interval method")

    samples = (pi_action[None, :] / candidate_action - 1.0) * targets[None, :] ** 2
    deterministic_lower = np.minimum(0.0, 1.0 / ratio_upper - 1.0) * target_bound**2
    deterministic_upper = np.maximum(0.0, 1.0 / ratio_lower - 1.0) * target_bound**2
    means = samples.mean(axis=1)
    lower = np.empty(candidate_count)
    upper = np.empty(candidate_count)
    log_term = np.log(2.0 * candidate_count / delta)
    for candidate in range(candidate_count):
        if ratio_lower[candidate] == ratio_upper[candidate] == 1.0:
            lower[candidate] = upper[candidate] = means[candidate] = 0.0
            continue
        width = deterministic_upper[candidate] - deterministic_lower[candidate]
        if interval_method == "hoeffding":
            radius = width * sqrt(log_term / (2.0 * sample_count))
        else:
            variance = float(np.var(samples[candidate], ddof=1))
            radius = sqrt(2.0 * variance * log_term / sample_count) + (
                7.0 * width * log_term / (3.0 * (sample_count - 1))
            )
        lower[candidate] = max(deterministic_lower[candidate], means[candidate] - radius)
        upper[candidate] = min(deterministic_upper[candidate], means[candidate] + radius)
    selected = int(np.argmin(upper))
    return DirectVarianceAudit(
        selected_index=selected,
        selected_behavior=candidate_action[selected],
        lower=lower,
        upper=upper,
        empirical_differences=means,
        deterministic_lower_bounds=deterministic_lower,
        deterministic_upper_bounds=deterministic_upper,
        strictly_certified=bool(upper[selected] < 0),
    )


def direct_contextual_density_block1_audit(
    target_action_density: np.ndarray,
    candidate_action_densities: np.ndarray,
    bootstrapped_targets: np.ndarray,
    density_ratio_lower: np.ndarray,
    density_ratio_upper: np.ndarray,
    *,
    target_bound: float,
    delta: float = 0.05,
    interval_method: str = "empirical_bernstein",
) -> DirectVarianceAudit:
    """Continuous-action form of the one-step paired audit.

    Proposition 1 depends on Radon--Nikodym density ratios, not discreteness.
    This named wrapper makes that semantics explicit while reusing the bounded
    paired statistic and simultaneous interval implementation.
    """

    return direct_contextual_block1_audit(
        target_action_density,
        candidate_action_densities,
        bootstrapped_targets,
        density_ratio_lower,
        density_ratio_upper,
        target_bound=target_bound,
        delta=delta,
        interval_method=interval_method,
    )


def direct_contextual_residual_audit(
    target_action_probability: np.ndarray,
    candidate_action_probabilities: np.ndarray,
    bootstrapped_targets: np.ndarray,
    frozen_baseline: np.ndarray,
    density_ratio_lower: np.ndarray,
    density_ratio_upper: np.ndarray,
    *,
    residual_bound: float,
    delta: float = 0.05,
    interval_method: str = "empirical_bernstein",
) -> DirectVarianceAudit:
    """Audit a baseline-plus-IS estimator through its frozen residual.

    The estimator under candidate mu is b(S) plus pi(A|S)/mu(A|S) times
    (Y-b(S)). Its mean is logger-invariant and its variance difference from
    the on-policy target Y equals the mean of
    (pi/mu-1) times (Y-b(S)) squared. The baseline may be misspecified but must
    be frozen independently of the audit sample.
    """

    targets = np.asarray(bootstrapped_targets, dtype=float)
    baseline = np.asarray(frozen_baseline, dtype=float)
    if targets.ndim != 1 or baseline.shape != targets.shape:
        raise ValueError("targets and frozen_baseline must be matching vectors")
    if residual_bound < 0:
        raise ValueError("residual_bound must be nonnegative")
    residual = targets - baseline
    if np.any(np.abs(residual) > residual_bound + 1e-12):
        raise ValueError("residual_bound must bound every target residual")
    return direct_contextual_block1_audit(
        target_action_probability,
        candidate_action_probabilities,
        residual,
        density_ratio_lower,
        density_ratio_upper,
        target_bound=residual_bound,
        delta=delta,
        interval_method=interval_method,
    )


def direct_baseline_pdis_variance_audit(
    states: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    target_policy: np.ndarray,
    candidate_behaviors: np.ndarray,
    baseline: np.ndarray,
    *,
    audit_policy: np.ndarray | None = None,
    reward_bound: float,
    baseline_bound: float,
    gamma: float = 1.0,
    delta: float = 0.05,
    interval_method: str = "empirical_bernstein",
    declared_lower_bounds: np.ndarray | None = None,
    declared_upper_bounds: np.ndarray | None = None,
    raw_on_policy_fallback: bool = False,
    return_paired_samples: bool = False,
) -> DirectVarianceAudit:
    """Audit learned behaviors for baseline-corrected PDIS.

    By default every candidate uses the same frozen action-dependent baseline
    and is compared with the same estimator sampled on-policy.  With
    ``raw_on_policy_fallback=True``, family index zero must be the target policy
    and denotes exact raw-return fallback; all other indices use the baseline
    estimator and are compared with that raw fallback.  The recursion is
    ``Z_t=rho_t(R_t+gamma*Z_{t+1}-b_t)+E_pi[b_t]``.  Candidate policies and the
    baseline must be frozen independently of the audit trajectories.
    """

    states_v = np.asarray(states, dtype=int)
    actions_v = np.asarray(actions, dtype=int)
    rewards_v = np.asarray(rewards, dtype=float)
    pi = np.asarray(target_policy, dtype=float)
    family = np.asarray(candidate_behaviors, dtype=float)
    base = np.asarray(baseline, dtype=float)
    eta = pi if audit_policy is None else np.asarray(audit_policy, dtype=float)
    if states_v.ndim != 2 or actions_v.ndim != 2 or rewards_v.shape != actions_v.shape:
        raise ValueError("states must be [N,H+1], actions and rewards [N,H]")
    episode_count, horizon = actions_v.shape
    if states_v.shape != (episode_count, horizon + 1):
        raise ValueError("states must contain H+1 entries")
    if pi.ndim != 3 or family.ndim != 4 or base.shape != pi.shape:
        raise ValueError("policy/baseline shapes must be [H,S,A] and [M,H,S,A]")
    if pi.shape[0] != horizon or family.shape[1:] != pi.shape or eta.shape != pi.shape:
        raise ValueError("candidate shape mismatch")
    if episode_count < 2 or not 0 < delta < 1 or not 0 <= gamma <= 1:
        raise ValueError("invalid sample size, delta, or gamma")
    if reward_bound <= 0 or baseline_bound < 0:
        raise ValueError("invalid deterministic bounds")
    if np.any(np.abs(rewards_v) > reward_bound + 1e-12):
        raise ValueError("reward_bound must bound audit rewards")
    if np.any(np.abs(base) > baseline_bound + 1e-12):
        raise ValueError("baseline_bound must bound the frozen baseline")
    if interval_method not in {"hoeffding", "empirical_bernstein"}:
        raise ValueError("unknown interval method")
    if np.any((family > 0) & (eta[None, ...] <= 0)) or np.any(
        (pi > 0) & (eta <= 0)
    ) or np.any((pi[None, ...] > 0) & (family <= 0)):
        raise ValueError("audit must cover target/candidates and candidates must cover target")
    if raw_on_policy_fallback and not np.allclose(family[0], pi, atol=0.0, rtol=0.0):
        raise ValueError("raw on-policy fallback requires family index zero to equal target")
    if np.any(states_v < 0) or np.any(states_v >= pi.shape[1]):
        raise ValueError("state index outside policy support")
    if np.any(actions_v < 0) or np.any(actions_v >= pi.shape[2]):
        raise ValueError("action index outside policy support")

    candidate_count = family.shape[0]
    declared_lower = (
        None if declared_lower_bounds is None else np.asarray(declared_lower_bounds, dtype=float)
    )
    declared_upper = (
        None if declared_upper_bounds is None else np.asarray(declared_upper_bounds, dtype=float)
    )
    if (declared_lower is None) != (declared_upper is None):
        raise ValueError("declared audit ranges require both lower and upper endpoints")
    if declared_lower is not None:
        if declared_lower.shape != (candidate_count,) or declared_upper.shape != (candidate_count,):
            raise ValueError("declared audit ranges must have one entry per candidate")
        if not np.all(np.isfinite(declared_lower)) or not np.all(np.isfinite(declared_upper)):
            raise ValueError("declared audit ranges must be finite")
        if np.any(declared_lower > declared_upper):
            raise ValueError("declared lower bounds cannot exceed upper bounds")
    samples = np.zeros((candidate_count, episode_count), dtype=float)
    deterministic_lower = np.zeros(candidate_count, dtype=float)
    deterministic_upper = np.zeros(candidate_count, dtype=float)
    target_likelihood_bound = 1.0
    target_estimator_bound = 0.0
    for stage in range(horizon):
        target_likelihood_bound *= float(np.max(pi[stage] / eta[stage]))
    for stage in range(horizon - 1, -1, -1):
        if raw_on_policy_fallback:
            target_estimator_bound = reward_bound + gamma * target_estimator_bound
        else:
            target_estimator_bound = (
                reward_bound + gamma * target_estimator_bound + 2.0 * baseline_bound
            )

    for candidate in range(candidate_count):
        mu = family[candidate]
        candidate_likelihood_bound = 1.0
        candidate_estimator_bound = 0.0
        for stage in range(horizon):
            candidate_likelihood_bound *= float(np.max(mu[stage] / eta[stage]))
        for stage in range(horizon - 1, -1, -1):
            ratio_bound = float(np.max(pi[stage] / mu[stage]))
            candidate_estimator_bound = ratio_bound * (
                reward_bound + gamma * candidate_estimator_bound + baseline_bound
            ) + baseline_bound
        deterministic_lower[candidate] = -target_likelihood_bound * target_estimator_bound**2
        deterministic_upper[candidate] = (
            candidate_likelihood_bound * candidate_estimator_bound**2
        )
        for episode in range(episode_count):
            likelihood = 1.0
            target_likelihood = 1.0
            candidate_estimate = 0.0
            target_estimate = 0.0
            for stage in range(horizon - 1, -1, -1):
                state = states_v[episode, stage]
                action = actions_v[episode, stage]
                baseline_mean = float(np.dot(pi[stage, state], base[stage, state]))
                candidate_ratio = pi[stage, state, action] / mu[stage, state, action]
                candidate_estimate = candidate_ratio * (
                    rewards_v[episode, stage]
                    + gamma * candidate_estimate
                    - base[stage, state, action]
                ) + baseline_mean
                if raw_on_policy_fallback:
                    target_estimate = rewards_v[episode, stage] + gamma * target_estimate
                else:
                    target_estimate = (
                        rewards_v[episode, stage]
                        + gamma * target_estimate
                        - base[stage, state, action]
                        + baseline_mean
                    )
            for stage in range(horizon):
                state = states_v[episode, stage]
                action = actions_v[episode, stage]
                likelihood *= mu[stage, state, action] / eta[stage, state, action]
                target_likelihood *= pi[stage, state, action] / eta[stage, state, action]
            samples[candidate, episode] = (
                likelihood * candidate_estimate**2
                - target_likelihood * target_estimate**2
            )
        if raw_on_policy_fallback and candidate == 0:
            samples[candidate] = 0.0
            deterministic_lower[candidate] = 0.0
            deterministic_upper[candidate] = 0.0
        if declared_lower is not None:
            deterministic_lower[candidate] = declared_lower[candidate]
            deterministic_upper[candidate] = declared_upper[candidate]
        if np.any(samples[candidate] < deterministic_lower[candidate] - 1e-9) or np.any(
            samples[candidate] > deterministic_upper[candidate] + 1e-9
        ):
            raise AssertionError("baseline audit variable exceeds deterministic range")

    means = samples.mean(axis=1)
    lower = np.empty(candidate_count, dtype=float)
    upper = np.empty(candidate_count, dtype=float)
    log_term = np.log(2.0 * candidate_count / delta)
    for candidate in range(candidate_count):
        exact_fallback = (
            raw_on_policy_fallback and candidate == 0
        ) or (
            not raw_on_policy_fallback
            and np.allclose(family[candidate], pi, atol=0.0, rtol=0.0)
        )
        if exact_fallback:
            lower[candidate] = upper[candidate] = means[candidate] = 0.0
            continue
        width = deterministic_upper[candidate] - deterministic_lower[candidate]
        if interval_method == "hoeffding":
            radius = width * sqrt(log_term / (2.0 * episode_count))
        else:
            variance = float(np.var(samples[candidate], ddof=1))
            radius = sqrt(2.0 * variance * log_term / episode_count) + (
                7.0 * width * log_term / (3.0 * (episode_count - 1))
            )
        lower[candidate] = max(deterministic_lower[candidate], means[candidate] - radius)
        upper[candidate] = min(deterministic_upper[candidate], means[candidate] + radius)
    selected = int(np.argmin(upper))
    return DirectVarianceAudit(
        selected_index=selected,
        selected_behavior=family[selected],
        lower=lower,
        upper=upper,
        empirical_differences=means,
        deterministic_lower_bounds=deterministic_lower,
        deterministic_upper_bounds=deterministic_upper,
        strictly_certified=bool(upper[selected] < 0),
        paired_samples=samples.copy() if return_paired_samples else None,
    )


def direct_pdis_variance_audit(
    states: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    target_policy: np.ndarray,
    candidate_behaviors: np.ndarray,
    *,
    audit_policy: np.ndarray | None = None,
    reward_bound: float,
    gamma: float = 1.0,
    delta: float = 0.05,
    interval_method: str = "empirical_bernstein",
) -> DirectVarianceAudit:
    """Directly certify logger second-moment differences on target-policy data.

    Candidate loggers must be frozen independently of this audit sample.  The
    known audit logger must cover both target and candidates; candidates must
    cover the target.  For candidate ``mu`` and audit logger ``eta``, the audit
    variable is ``(P_mu/P_eta) Z_mu^2 - (P_pi/P_eta) G_pi^2``.
    """

    states_v = np.asarray(states, dtype=int)
    actions_v = np.asarray(actions, dtype=int)
    rewards_v = np.asarray(rewards, dtype=float)
    pi = np.asarray(target_policy, dtype=float)
    family = np.asarray(candidate_behaviors, dtype=float)
    eta = pi if audit_policy is None else np.asarray(audit_policy, dtype=float)
    if states_v.ndim != 2 or actions_v.ndim != 2 or rewards_v.shape != actions_v.shape:
        raise ValueError("states must be [N,H+1], actions and rewards [N,H]")
    episode_count, horizon = actions_v.shape
    if states_v.shape != (episode_count, horizon + 1):
        raise ValueError("states must contain H+1 entries")
    if pi.ndim != 3 or pi.shape[0] != horizon or family.ndim != 4:
        raise ValueError("policy shapes must be [H,S,A] and [K,H,S,A]")
    if family.shape[1:] != pi.shape or eta.shape != pi.shape or episode_count < 2:
        raise ValueError("candidate shape mismatch or too few audit episodes")
    if not 0 < delta < 1 or reward_bound <= 0 or not 0 <= gamma <= 1:
        raise ValueError("invalid delta, reward bound, or gamma")
    if np.any(np.abs(rewards_v) > reward_bound + 1e-12):
        raise ValueError("reward_bound must bound audit rewards")
    if interval_method not in {"hoeffding", "empirical_bernstein"}:
        raise ValueError("unknown interval method")
    if np.any((family > 0) & (eta[None, ...] <= 0)) or np.any(
        (pi > 0) & (eta <= 0)
    ) or np.any((pi[None, ...] > 0) & (family <= 0)):
        raise ValueError("audit must cover target/candidates and candidates must cover target")

    candidate_count = family.shape[0]
    samples = np.zeros((candidate_count, episode_count), dtype=float)
    deterministic_lower = np.zeros(candidate_count, dtype=float)
    deterministic_upper = np.zeros(candidate_count, dtype=float)
    target_return_bound = reward_bound * sum(gamma**stage for stage in range(horizon))
    for candidate in range(candidate_count):
        mu = family[candidate]
        likelihood_bound = 1.0
        target_likelihood_bound = 1.0
        cumulative_target_bound = 1.0
        pdis_bound = 0.0
        for stage in range(horizon):
            likelihood_bound *= float(np.max(mu[stage] / eta[stage]))
            target_likelihood_bound *= float(np.max(pi[stage] / eta[stage]))
            cumulative_target_bound *= float(np.max(pi[stage] / mu[stage]))
            pdis_bound += gamma**stage * cumulative_target_bound * reward_bound
        deterministic_lower[candidate] = -target_likelihood_bound * target_return_bound**2
        deterministic_upper[candidate] = likelihood_bound * pdis_bound**2
        for episode in range(episode_count):
            likelihood = 1.0
            target_likelihood = 1.0
            cumulative_target = 1.0
            pdis_return = 0.0
            target_return = 0.0
            for stage in range(horizon):
                state = states_v[episode, stage]
                action = actions_v[episode, stage]
                likelihood *= mu[stage, state, action] / eta[stage, state, action]
                target_likelihood *= pi[stage, state, action] / eta[stage, state, action]
                cumulative_target *= pi[stage, state, action] / mu[stage, state, action]
                pdis_return += gamma**stage * cumulative_target * rewards_v[episode, stage]
                target_return += gamma**stage * rewards_v[episode, stage]
            samples[candidate, episode] = (
                likelihood * pdis_return**2 - target_likelihood * target_return**2
            )
        if np.any(samples[candidate] < deterministic_lower[candidate] - 1e-9) or np.any(
            samples[candidate] > deterministic_upper[candidate] + 1e-9
        ):
            raise AssertionError("direct audit variable exceeds deterministic range")

    means = samples.mean(axis=1)
    lower = np.empty(candidate_count, dtype=float)
    upper = np.empty(candidate_count, dtype=float)
    log_term = np.log(2.0 * candidate_count / delta)
    for candidate in range(candidate_count):
        if np.allclose(family[candidate], pi, atol=0.0, rtol=0.0):
            lower[candidate] = upper[candidate] = means[candidate] = 0.0
            continue
        width = deterministic_upper[candidate] - deterministic_lower[candidate]
        if interval_method == "hoeffding":
            radius = width * sqrt(log_term / (2.0 * episode_count))
        else:
            variance = float(np.var(samples[candidate], ddof=1))
            radius = sqrt(2.0 * variance * log_term / episode_count) + (
                7.0 * width * log_term / (3.0 * (episode_count - 1))
            )
        lower[candidate] = max(deterministic_lower[candidate], means[candidate] - radius)
        upper[candidate] = min(deterministic_upper[candidate], means[candidate] + radius)
    selected = int(np.argmin(upper))
    return DirectVarianceAudit(
        selected_index=selected,
        selected_behavior=family[selected],
        lower=lower,
        upper=upper,
        empirical_differences=means,
        deterministic_lower_bounds=deterministic_lower,
        deterministic_upper_bounds=deterministic_upper,
        strictly_certified=bool(upper[selected] < 0),
    )


def direct_block_variance_audit(
    states: np.ndarray,
    actions: np.ndarray,
    rewards: np.ndarray,
    target_policy: np.ndarray,
    candidate_behaviors: np.ndarray,
    bootstrap_value: np.ndarray,
    *,
    audit_policy: np.ndarray | None = None,
    reward_bound: float,
    bootstrap_bound: float,
    gamma: float = 1.0,
    delta: float = 0.05,
    interval_method: str = "empirical_bernstein",
) -> DirectVarianceAudit:
    """Certify logger variance differences for a fixed bootstrapped block.

    For block length ``K`` and any bootstrap function ``v`` frozen before the
    audit sample, the candidate target is

    ``Y_mu = sum_t gamma^t prod_{j<=t}(pi_j/mu_j) R_t
              + gamma^K prod_{j<K}(pi_j/mu_j) v(S_K)``.

    Change of measure makes its mean independent of ``mu`` even when ``v`` is
    inaccurate.  Thus its second-moment difference is exactly its variance
    difference.  The deterministic confidence range depends on ``K`` rather
    than on the remaining episode horizon.
    """

    states_v = np.asarray(states, dtype=int)
    actions_v = np.asarray(actions, dtype=int)
    rewards_v = np.asarray(rewards, dtype=float)
    pi = np.asarray(target_policy, dtype=float)
    family = np.asarray(candidate_behaviors, dtype=float)
    bootstrap = np.asarray(bootstrap_value, dtype=float)
    eta = pi if audit_policy is None else np.asarray(audit_policy, dtype=float)
    if states_v.ndim != 2 or actions_v.ndim != 2 or rewards_v.shape != actions_v.shape:
        raise ValueError("states must be [N,K+1], actions and rewards [N,K]")
    sample_count, block_length = actions_v.shape
    if states_v.shape != (sample_count, block_length + 1):
        raise ValueError("states must contain K+1 entries")
    if pi.ndim != 3 or pi.shape[0] != block_length or family.ndim != 4:
        raise ValueError("policy shapes must be [K,S,A] and [M,K,S,A]")
    if family.shape[1:] != pi.shape or eta.shape != pi.shape or sample_count < 2:
        raise ValueError("candidate shape mismatch or too few audit blocks")
    if bootstrap.shape != (pi.shape[1],) or not np.all(np.isfinite(bootstrap)):
        raise ValueError("bootstrap_value must have one finite entry per state")
    if not 0 < delta < 1 or reward_bound <= 0 or bootstrap_bound < 0 or not 0 <= gamma <= 1:
        raise ValueError("invalid delta or deterministic bounds")
    if np.any(np.abs(rewards_v) > reward_bound + 1e-12):
        raise ValueError("reward_bound must bound audit rewards")
    if np.any(np.abs(bootstrap) > bootstrap_bound + 1e-12):
        raise ValueError("bootstrap_bound must bound bootstrap_value")
    if interval_method not in {"hoeffding", "empirical_bernstein"}:
        raise ValueError("unknown interval method")
    if np.any((family > 0) & (eta[None, ...] <= 0)) or np.any(
        (pi > 0) & (eta <= 0)
    ) or np.any((pi[None, ...] > 0) & (family <= 0)):
        raise ValueError("audit must cover target/candidates and candidates must cover target")
    if np.any(states_v < 0) or np.any(states_v >= pi.shape[1]):
        raise ValueError("state index outside policy/bootstrap support")
    if np.any(actions_v < 0) or np.any(actions_v >= pi.shape[2]):
        raise ValueError("action index outside policy support")

    candidate_count = family.shape[0]
    samples = np.zeros((candidate_count, sample_count), dtype=float)
    deterministic_lower = np.zeros(candidate_count, dtype=float)
    deterministic_upper = np.zeros(candidate_count, dtype=float)
    target_target_bound = reward_bound * sum(
        gamma**stage for stage in range(block_length)
    ) + gamma**block_length * bootstrap_bound
    for candidate in range(candidate_count):
        mu = family[candidate]
        likelihood_bound = 1.0
        target_likelihood_bound = 1.0
        cumulative_target_bound = 1.0
        candidate_target_bound = 0.0
        for stage in range(block_length):
            likelihood_bound *= float(np.max(mu[stage] / eta[stage]))
            target_likelihood_bound *= float(np.max(pi[stage] / eta[stage]))
            cumulative_target_bound *= float(np.max(pi[stage] / mu[stage]))
            candidate_target_bound += gamma**stage * cumulative_target_bound * reward_bound
        candidate_target_bound += (
            gamma**block_length * cumulative_target_bound * bootstrap_bound
        )
        deterministic_lower[candidate] = -target_likelihood_bound * target_target_bound**2
        deterministic_upper[candidate] = likelihood_bound * candidate_target_bound**2
        for sample in range(sample_count):
            likelihood = 1.0
            target_likelihood = 1.0
            cumulative_target = 1.0
            candidate_target = 0.0
            target_target = 0.0
            for stage in range(block_length):
                state = states_v[sample, stage]
                action = actions_v[sample, stage]
                likelihood *= mu[stage, state, action] / eta[stage, state, action]
                target_likelihood *= pi[stage, state, action] / eta[stage, state, action]
                cumulative_target *= pi[stage, state, action] / mu[stage, state, action]
                candidate_target += (
                    gamma**stage * cumulative_target * rewards_v[sample, stage]
                )
                target_target += gamma**stage * rewards_v[sample, stage]
            terminal_state = states_v[sample, block_length]
            candidate_target += (
                gamma**block_length * cumulative_target * bootstrap[terminal_state]
            )
            target_target += gamma**block_length * bootstrap[terminal_state]
            samples[candidate, sample] = (
                likelihood * candidate_target**2
                - target_likelihood * target_target**2
            )
        if np.any(samples[candidate] < deterministic_lower[candidate] - 1e-9) or np.any(
            samples[candidate] > deterministic_upper[candidate] + 1e-9
        ):
            raise AssertionError("block audit variable exceeds deterministic range")

    means = samples.mean(axis=1)
    lower = np.empty(candidate_count, dtype=float)
    upper = np.empty(candidate_count, dtype=float)
    log_term = np.log(2.0 * candidate_count / delta)
    for candidate in range(candidate_count):
        if np.allclose(family[candidate], pi, atol=0.0, rtol=0.0):
            lower[candidate] = upper[candidate] = means[candidate] = 0.0
            continue
        width = deterministic_upper[candidate] - deterministic_lower[candidate]
        if interval_method == "hoeffding":
            radius = width * sqrt(log_term / (2.0 * sample_count))
        else:
            variance = float(np.var(samples[candidate], ddof=1))
            radius = sqrt(2.0 * variance * log_term / sample_count) + (
                7.0 * width * log_term / (3.0 * (sample_count - 1))
            )
        lower[candidate] = max(deterministic_lower[candidate], means[candidate] - radius)
        upper[candidate] = min(deterministic_upper[candidate], means[candidate] + radius)
    selected = int(np.argmin(upper))
    return DirectVarianceAudit(
        selected_index=selected,
        selected_behavior=family[selected],
        lower=lower,
        upper=upper,
        empirical_differences=means,
        deterministic_lower_bounds=deterministic_lower,
        deterministic_upper_bounds=deterministic_upper,
        strictly_certified=bool(upper[selected] < 0),
    )


def certified_behavior(
    pi: Iterable[float],
    lower: Iterable[float],
    upper: Iterable[float],
    *,
    grid_size: int = 2001,
    tolerance: float = 1e-12,
) -> CertifiedBehavior:
    """Choose the best paired-certified interpolation toward the robust logger.

    ``lambda=0`` is the on-policy logger and is always feasible with paired
    bound zero.  We evaluate a deterministic grid and select the interpolation
    with the smallest paired worst-case difference, breaking ties toward the
    smallest change.  Therefore the returned logger is never certified worse
    than on-policy sampling when the simultaneous box covers the truth.
    """

    if grid_size < 2:
        raise ValueError("grid_size must be at least two")
    pi_v = _probability_vector(pi, "pi")
    lower_v = _moment_vector(lower, "lower")
    upper_v = _moment_vector(upper, "upper")
    if not (pi_v.shape == lower_v.shape == upper_v.shape):
        raise ValueError("pi, lower, and upper must have the same shape")
    robust = variance_optimal_behavior(pi_v, upper_v)
    best_lambda = 0.0
    best_mu = pi_v.copy()
    best_bound = 0.0
    for interpolation in np.linspace(0.0, 1.0, grid_size):
        candidate = (1.0 - interpolation) * pi_v + interpolation * robust
        bound = worst_case_paired_difference(pi_v, candidate, lower_v, upper_v)
        if bound < best_bound - tolerance:
            best_lambda = float(interpolation)
            best_mu = candidate
            best_bound = float(bound)
    return CertifiedBehavior(
        behavior=best_mu,
        robust_behavior=robust,
        interpolation=best_lambda,
        worst_case_difference=best_bound,
        strictly_certified=best_bound < -tolerance,
    )


def hoeffding_box(
    samples_by_action: Iterable[Iterable[float]], *, delta: float = 0.05
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simultaneous Hoeffding box for action moments in ``[0,1]``."""

    samples = [np.asarray(tuple(action_samples), dtype=float) for action_samples in samples_by_action]
    if len(samples) < 2 or not 0 < delta < 1:
        raise ValueError("at least two actions and delta in (0,1) are required")
    if any(sample.ndim != 1 or sample.size == 0 for sample in samples):
        raise ValueError("each action must have at least one one-dimensional sample")
    if any(np.any(~np.isfinite(sample)) or np.any((sample < 0) | (sample > 1)) for sample in samples):
        raise ValueError("all samples must lie in [0,1]")
    action_count = len(samples)
    means = np.asarray([float(sample.mean()) for sample in samples])
    radii = np.asarray(
        [sqrt(log(2.0 * action_count / delta) / (2.0 * sample.size)) for sample in samples]
    )
    return means, np.maximum(0.0, means - radii), np.minimum(1.0, means + radii)
