import pytest

from pathologist.grpo.metric_profile import REDUCED_LIBERO_METRICS, select_metric_features


def test_reduced_selects_only_original_libero_signals_without_copying_values():
    required = ("action_discontinuity", "motion_smoothness", "velocity_spike", "stalling")
    metrics = {name: object() for name in (*required, "visual_flow", "eef_angular_jerk",
                                           "gripper_aperture_speed", "audio_spectral_flux")}
    selected = select_metric_features(metrics)
    assert tuple(selected) == REDUCED_LIBERO_METRICS == required
    assert all(selected[name] is metrics[name] for name in required)
    assert "visual_flow" in metrics


def test_reduced_refuses_missing_required_streams():
    metrics = {"stalling": object(), "action_discontinuity": object(), "eef_angular_jerk": object()}
    with pytest.raises(ValueError) as error:
        select_metric_features(metrics, "reduced")
    assert "motion_smoothness" in str(error.value)
    assert "velocity_spike" in str(error.value)


def test_full_preserves_available_features_and_order_even_without_reduced_streams():
    metrics = {"visual_flow": object(), "custom": object()}
    selected = select_metric_features(metrics, "full")
    assert list(selected.items()) == list(metrics.items())
    assert selected is not metrics
    with pytest.raises(ValueError, match="Unknown metric profile"):
        select_metric_features(metrics, "typo")
