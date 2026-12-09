"""Select the LIBERO metric streams used for GRPO scoring."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TypeVar


METRIC_PROFILES = ("reduced", "full")
REDUCED_LIBERO_METRICS = (
    "action_discontinuity",
    "motion_smoothness",
    "velocity_spike",
    "stalling",
)

_T = TypeVar("_T")


def select_metric_features(metrics: Mapping[str, _T], profile: str = "reduced") -> dict[str, _T]:
    """Select scoring inputs without copying arrays. Full keeps all available streams."""
    if profile == "full":
        return dict(metrics)
    if profile != "reduced":
        raise ValueError(f"Unknown metric profile {profile!r}; expected one of {METRIC_PROFILES}")
    missing = [name for name in REDUCED_LIBERO_METRICS if name not in metrics]
    if missing:
        raise ValueError(f"Reduced metric profile missing required metrics: {', '.join(missing)}")
    return {name: metrics[name] for name in REDUCED_LIBERO_METRICS}
