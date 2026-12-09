"""Pooled ECOD trajectory rewards, independent of the rollout environment."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np


# Default aggregate-tail overrides in pathologist.metrics.surprise. Other
# metrics retain three distinct branches until after the cross-metric sum.
_LEFT = {"stalling", "eef_translational_stalling", "eef_rotational_stalling"}
_RIGHT = {"gripper_aperture_speed", "audio_spectral_flux"}
_EPSILON = 1e-12


@dataclass(frozen=True)
class Trajectory:
    """One unpadded episode, with aligned measurements through termination.

    Timestamps are in seconds. Each metric is shaped (time,) or
    (time, components); component order must be consistent across episodes.
    """

    timestamps: np.ndarray
    metrics: Mapping[str, np.ndarray]
    success: bool | int


@dataclass(frozen=True)
class TrajectoryScore:
    area: float
    quality: float
    reward: float
    rank_in_outcome: int | None = None
    curve: np.ndarray | None = field(default=None, repr=False, compare=False)


def _numeric(value: object, name: str, *, allow_bool: bool = False) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in ("biuf" if allow_bool else "iuf"):
        raise ValueError(f"{name} must be real numeric data")
    array = array.astype(np.float64, copy=False)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def _scalar(value: object, name: str, *, allow_bool: bool = False) -> float:
    array = _numeric(value, name, allow_bool=allow_bool)
    if array.ndim != 0:
        raise ValueError(f"{name} must be a scalar")
    return float(array)


def _validated(episodes: Sequence[Trajectory], label: str) -> list[Trajectory]:
    result = []
    for i, episode in enumerate(episodes):
        prefix = f"{label}[{i}]"
        if not isinstance(episode, Trajectory):
            raise ValueError(f"{prefix} must be a Trajectory")
        t = _numeric(episode.timestamps, f"{prefix}.timestamps")
        if t.ndim != 1 or t.size < 2 or np.any(t[1:] <= t[:-1]):
            raise ValueError(f"{prefix} needs at least two strictly increasing timestamps")
        success = _scalar(episode.success, f"{prefix}.success", allow_bool=True)
        if success not in (0, 1):
            raise ValueError(f"{prefix}.success must be binary")
        if not isinstance(episode.metrics, Mapping) or not episode.metrics:
            raise ValueError(f"{prefix} needs a nonempty metrics mapping")
        metrics = {}
        for name, raw in episode.metrics.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"{prefix} metric names must be nonempty strings")
            values = _numeric(raw, f"{prefix}.{name}", allow_bool=True)
            if values.ndim == 1:
                values = values[:, None]
            if values.ndim != 2 or values.shape[0] != t.size or not values.shape[1]:
                raise ValueError(f"{prefix}.{name} must be aligned with timestamps and have components")
            metrics[name] = values
        result.append(Trajectory(t, metrics, int(success)))
    if not result:
        raise ValueError(f"{label} must not be empty")
    return result


def _skew_sign(values: np.ndarray, weights: np.ndarray | None) -> int:
    # Only the sign of the third central moment is needed. Rescale first to
    # avoid overflow when cubing; tolerate roundoff on symmetric populations.
    mid = 0.5 * values[0] + 0.5 * values[-1]
    centered = values - mid
    radius = np.max(np.abs(centered))
    if radius == 0:
        return 0
    centered /= radius
    centered -= np.average(centered, weights=weights)
    cubes = centered**3
    moment = np.average(cubes, weights=weights)
    roundoff = 16 * np.finfo(float).eps * np.average(np.abs(cubes), weights=weights)
    return 0 if abs(moment) <= roundoff else int(np.sign(moment))


def _component_tails(
    sample: np.ndarray, pool: np.ndarray, weights: np.ndarray | None, name: str
) -> np.ndarray:
    order = np.argsort(pool)
    values = pool[order]
    below = np.searchsorted(values, sample, side="left")
    through = np.searchsorted(values, sample, side="right")
    if weights is None:
        left_p = through / values.size
        right_p = (values.size - below) / values.size
    else:
        weights = weights[order]
        prefix = np.r_[0.0, np.cumsum(weights)]
        suffix = np.r_[np.cumsum(weights[::-1])[::-1], 0.0]
        left_p = prefix[through] / prefix[-1]
        right_p = suffix[below] / suffix[0]
    left = -np.log(np.maximum(left_p, _EPSILON))
    right = -np.log(np.maximum(right_p, _EPSILON))
    if name in _LEFT or name in _RIGHT:
        # A directional override replaces *all* aggregate branches.
        selected = left if name in _LEFT else right
        return np.stack((selected, selected, selected))
    sign = _skew_sign(values, weights)
    skew = left if sign < 0 else right if sign > 0 else left + right
    return np.stack((left, right, skew))


def score_group(
    trajectories: Sequence[Trajectory], *, scale: float, bonus_weight: float = 0.1,
    reference: Sequence[Trajectory] | None = None, equal_episode_weight: bool = False,
    rarity_measure: str = "area",
    bonus_mode: str = "continuous",
    return_curves: bool = False,
) -> list[TrajectoryScore]:
    """Score one group collected under the same policy, task and initial state.

    Callers form the group and trim any padding before constructing trajectories.
    By default every valid timestamp in the group contributes one observation
    to the ECDF and skew. For an offline fixed-reference ablation, pass the
    same held-out task-specific episodes as ``reference`` on each call; scored
    episodes then contribute no observations to the reference distribution.
    ``equal_episode_weight=True`` gives each reference episode equal total mass
    regardless of length. Neither option changes the integration measure.

    Returns the raw trapezoid area I even when scoring its time average.
    With return_curves=True, also return its exact unsmoothed integrand on
    each input episode's own timestamp grid; ranking never changes this curve.
    With ``rarity_measure="per_second"``, use I/(t_last-t_first) before
    computing quality. This excludes unscored derivative warm-up, padding and
    post-terminal time. ``scale`` must be positive and in the chosen units.

    With ``bonus_mode="rank"``, use descending dense ranks separately within
    each outcome (largest rarity = rank 1, exact ties share rank). For group
    size G, Q = rank / G and R = success + bonus_weight * Q. A target increment
    of 0.1 therefore uses bonus_weight = 0.1 * G (<1). No calibration scale
    enters the ordinal bonus and neither input order nor RNG slot breaks ties.
    """
    scale = _scalar(scale, "scale")
    bonus_weight = _scalar(bonus_weight, "bonus_weight")
    if scale <= 0 or not 0 <= bonus_weight < 1:
        raise ValueError("scale must be positive and bonus_weight must be in [0, 1)")
    if rarity_measure not in ("area", "per_second"):
        raise ValueError("rarity_measure must be 'area' or 'per_second'")
    if bonus_mode not in ("continuous", "rank"):
        raise ValueError("bonus_mode must be 'continuous' or 'rank'")
    if not isinstance(equal_episode_weight, (bool, np.bool_)):
        raise ValueError("equal_episode_weight must be boolean")
    group = _validated(trajectories, "trajectories")
    pool = group if reference is None else _validated(reference, "reference")
    schema = {k: v.shape[1] for k, v in group[0].metrics.items()}
    for episode in (*group[1:], *(pool if reference is not None else ())):
        if {k: v.shape[1] for k, v in episode.metrics.items()} != schema:
            raise ValueError("all trajectories and reference episodes must have matching metrics and component counts")

    weights = None
    if equal_episode_weight:
        weights = np.concatenate([
            np.full(e.timestamps.size, 1 / e.timestamps.size) for e in pool
        ])
    n = sum(e.timestamps.size for e in group)
    totals = np.zeros((3, n))
    for name in sorted(schema):
        samples = np.concatenate([e.metrics[name] for e in group])
        population = samples if reference is None else np.concatenate([e.metrics[name] for e in pool])
        metric = np.zeros_like(totals)
        for component in range(schema[name]):
            tails = _component_tails(samples[:, component], population[:, component], weights, name)
            np.maximum(metric, tails, out=metric)
        totals += metric
    scores = totals.max(axis=0)

    output = []
    rarities = []
    start = 0
    for episode in group:
        end = start + episode.timestamps.size
        rows = scores[start:end]
        with np.errstate(over="ignore", invalid="ignore"):
            area = float(np.sum((rows[1:] + rows[:-1]) * 0.5 * np.diff(episode.timestamps)))
        if not np.isfinite(area):
            raise ValueError("nonfinite integrated area; check timestamp range")
        rarity = area
        if rarity_measure == "per_second":
            span = float(episode.timestamps[-1] - episode.timestamps[0])
            if not np.isfinite(span) or span <= 0:
                raise ValueError("rarity per second requires positive finite scored time")
            rarity = area / span
            if not np.isfinite(rarity):
                raise ValueError("nonfinite rarity per second")
        # Algebraically scale/(scale+rarity), without overflowing the sum.
        if rarity <= scale:
            quality = 1 / (1 + rarity / scale)
        else:
            ratio = scale / rarity
            quality = ratio / (1 + ratio)
        # 1 + nextafter(1, 0) rounds to 2 under IEEE round-to-nearest. Keep
        # the user's strict upper bound even at that last representable lambda.
        reward = min(episode.success + bonus_weight * quality, float(np.nextafter(2., 1.)))
        output.append(TrajectoryScore(area, quality, reward, curve=rows.copy() if return_curves else None))
        rarities.append(rarity)
        start = end
    if bonus_mode == "rank":
        ranks = {
            outcome: {r: j for j, r in enumerate(sorted(
                {r for r, tr in zip(rarities, group) if tr.success == outcome}, reverse=True), start=1)}
            for outcome in (0, 1)
        }
        for i, (tr, rarity) in enumerate(zip(group, rarities)):
            rank = ranks[tr.success][rarity]
            quality = rank / len(group)
            reward = min(tr.success + bonus_weight * quality, float(np.nextafter(2., 1.)))
            output[i] = TrajectoryScore(output[i].area, quality, reward, rank, output[i].curve)
    return output
