"""Numerical unit tests for the pooled ECOD reward (no rollout dependencies)."""

import math

import numpy as np
import pytest

from pathologist.grpo.reward import Trajectory, score_group


def episode(*, t=(0, 1), success=False, **metrics):
    return Trajectory(np.array(t), {k: np.array(v) for k, v in metrics.items()}, success)


def test_group_pools_all_valid_rows_using_inclusive_ties_and_preserves_order():
    low = episode(stalling=[0, 0], success=True)
    high = episode(t=np.arange(6), stalling=np.ones(6))
    high_score, low_score = score_group([high, low], scale=math.log(4))
    # 2 of 8 pooled rows <= 0. Tied observations have the same inclusive rank.
    assert low_score.area == pytest.approx(math.log(4))
    assert low_score.quality == pytest.approx(0.5)
    assert low_score.reward == pytest.approx(1.05)
    assert (high_score.area, high_score.quality, high_score.reward) == (0, 1, 0.1)
    assert score_group([low], scale=1)[0].area == 0


@pytest.mark.parametrize("mode", ["continuous", "rank"])
def test_optional_curve_is_unsmoothed_integrand_on_each_original_grid(mode):
    a = episode(t=[.2, .4, .9], stalling=[1, 0, 0], success=True)
    b = episode(t=[.2, .3], stalling=[1, 1])
    kwargs = dict(scale=1, bonus_mode=mode, rarity_measure="per_second")
    default = score_group([a, b], **kwargs)
    shown = score_group([a, b], **kwargs, return_curves=True)
    assert default == shown and all(s.curve is None for s in default)
    rare = -math.log(2/5)
    np.testing.assert_allclose(shown[0].curve, [0, rare, rare])
    np.testing.assert_array_equal(shown[1].curve, [0, 0])
    assert shown[0].area == pytest.approx((.2*.5 + .5)*rare)


@pytest.mark.parametrize(("name", "rare", "common"), [
    ("stalling", 0, 10),
    ("eef_translational_stalling", 0, 10),
    ("eef_rotational_stalling", 0, 10),
    ("gripper_aperture_speed", 10, 0),
    ("audio_spectral_flux", 10, 0),
])
def test_directional_metric_uses_only_its_declared_tail(name, rare, common):
    ref = episode(t=range(4), **{name: [rare, common, common, common]})
    a = episode(**{name: [rare, rare]})
    b = episode(**{name: [common, common]})
    scores = score_group([a, b], scale=1, reference=[ref])
    assert [s.area for s in scores] == pytest.approx([math.log(4), 0])


def test_reduce_components_within_each_tail_then_sum_features_before_max():
    pos = np.array([0, 1, 2, 10])  # Positive skew uses the right-tail branch.
    ref = episode(t=range(4), pair=np.column_stack([pos, pos]), single=pos)
    opposite = episode(pair=[[0, 0], [0, 0]], single=[10, 10])
    crossed = episode(pair=[[0, 10], [0, 10]], single=[0, 0])
    scores = score_group([opposite, crossed], scale=1, reference=[ref])
    # Opposite rare tails cannot be summed. In crossed, the first component
    # supplies a rare left tail even though the second component is large.
    assert [s.area for s in scores] == pytest.approx([math.log(4), 2 * math.log(4)])


def test_reference_skew_is_per_component_and_can_dominate_both_other_sums():
    ref = episode(t=range(4), pos=[0, 0, 0, 8], neg=[-8, 0, 0, 0])
    extreme = episode(pos=[8, 8], neg=[-8, -8])
    score, = score_group([extreme], reference=[ref], scale=1)
    assert score.area == pytest.approx(2 * math.log(4))
    sym = episode(t=range(3), x=[0, 1, 2])
    middle = episode(x=[1, 1])
    assert score_group([middle], reference=[sym], scale=1)[0].area == pytest.approx(2 * math.log(1.5))


def test_fixed_reference_excludes_candidates_and_handles_unseen_extremes():
    ref = [episode(stalling=[2, 3])]
    novel = episode(stalling=[1, 1])
    first, = score_group([novel], scale=1, reference=ref)
    _, again = score_group([episode(stalling=[0, 0]), novel], scale=1, reference=ref)
    assert first == again
    assert first.area == pytest.approx(-math.log(1e-12))
    assert score_group([novel], scale=1)[0].area == 0


def test_equal_episode_weight_changes_ecdf_and_skew_not_integration():
    short = episode(stalling=[0, 0])
    long = episode(t=np.arange(6), stalling=np.ones(6))
    scores = score_group([short, long], scale=1, equal_episode_weight=True)
    assert [s.area for s in scores] == pytest.approx([math.log(2), 0])

    ref = [episode(x=[0, 0]), episode(t=np.arange(6), x=np.ones(6))]
    mid = episode(t=[2, 5], x=[0.5, 0.5])
    score, = score_group([mid], scale=1, reference=ref, equal_episode_weight=True)
    # Equal mass at 0 and 1 => zero skew. Between them both tails contribute.
    assert score.area == pytest.approx(3 * (math.log(2) + math.log(2)))


def test_integrates_irregular_elapsed_seconds_with_no_duration_normalization():
    ref = [episode(t=range(4), stalling=[0, 10, 10, 10])]
    metric = {"stalling": [0, 10, 10]}
    normal = episode(t=[7, 10, 12], **metric)
    stretched = episode(t=[2, 8, 12], **metric)
    a, b = score_group([normal, stretched], reference=ref, scale=1.5 * math.log(4))
    # Scores [log(4), 0, 0]: a triangle spanning the first interval only.
    assert a.area == pytest.approx(1.5 * math.log(4))
    assert b.area == pytest.approx(2 * a.area)
    assert (a.quality, b.quality) == pytest.approx((0.5, 1 / 3))


def test_rate_is_invariant_to_time_stretch_and_uses_only_scored_seconds():
    a = episode(t=[10, 11, 13], stalling=[0, 0, 1], success=True)
    b = episode(t=[30, 34, 42], stalling=[0, 0, 1], success=False)
    raw = score_group([a, b], scale=1)
    rates = score_group([a, b], scale=1, rarity_measure="per_second")
    assert raw[0].quality > raw[1].quality
    assert rates[1].area == pytest.approx(4 * rates[0].area)
    assert rates[0].quality == pytest.approx(1 / (1 + raw[0].area / 3))
    assert rates[0].quality == pytest.approx(rates[1].quality)
    assert rates[0].reward - rates[1].reward == pytest.approx(1.)
    with pytest.raises(ValueError, match="rarity_measure"):
        score_group([a], scale=1, rarity_measure="per_frame")


def test_success_dominates_quality_and_zero_weight_recovers_binary_reward():
    good_failure = episode(stalling=[1, 1])
    bad_success = episode(t=[0, 1e5], stalling=[0, 0], success=True)
    group = [good_failure, bad_success]
    fail, win = score_group(group, scale=1, bonus_weight=0.99)
    assert 0 < win.quality < fail.quality == 1
    assert fail.reward == 0.99 < 1 <= win.reward <= 1.99
    assert [s.reward for s in score_group(group, scale=1, bonus_weight=0)] == [0, 1]


def test_dense_ranks_within_outcome_assign_exact_tenths_and_do_not_break_ties_by_slot():
    group = [episode(stalling=[v, v], success=y) for v, y in (
        (0, 1), (6, 0), (3, 1), (0, 1), (4, 0), (5, 1))]
    scores = score_group(group, scale=3, bonus_weight=.6, rarity_measure="per_second", bonus_mode="rank")
    assert [s.rank_in_outcome for s in scores] == [1, 2, 2, 1, 1, 3]
    assert [s.reward for s in scores] == pytest.approx([1.1, .2, 1.2, 1.1, .1, 1.3])
    assert [s.quality for s in scores] == pytest.approx([s.rank_in_outcome / 6 for s in scores])
    assert scores == list(reversed(score_group(group[::-1], scale=999, bonus_weight=.6,
                                                rarity_measure="per_second", bonus_mode="rank")))


@pytest.mark.parametrize("outcome", (0, 1))
def test_six_distinct_ranks_and_rate_vs_area(outcome):
    group = [episode(t=[0, 100 if v == 4 else 1], stalling=[v, v], success=outcome) for v in range(6)]
    ranks = score_group(group, scale=1, bonus_weight=.6, bonus_mode="rank", rarity_measure="per_second")
    assert [s.reward for s in ranks] == pytest.approx([outcome + .1*i for i in range(1, 7)])
    integral = score_group(group, scale=1, bonus_weight=.6, bonus_mode="rank")
    assert integral[4].rank_in_outcome == 1 and ranks[4].rank_in_outcome == 5


def test_last_float_below_one_cannot_round_a_success_reward_up_to_two():
    same = episode(x=[0, 0], success=True)
    result, = score_group([same], scale=1, bonus_weight=np.nextafter(1., 0.))
    assert result.quality == 1 and 1 <= result.reward < 2


@pytest.mark.parametrize("bad", [
    episode(t=[], x=[]), episode(t=[0], x=[1]), episode(t=[1, 1], x=[1, 2]),
    episode(t=[2, 1], x=[1, 2]), episode(t=[0, np.inf], x=[1, 2]),
    episode(x=[1]), episode(x=[0, np.nan]), episode(x=np.zeros((2, 0))),
    episode(x=np.zeros((2, 1, 1))), episode(), episode(x=[1, 2], success=2),
    episode(x=[1, 2], success=np.nan), episode(x=["1", "2"]),
])
def test_invalid_trajectories_are_rejected(bad):
    with pytest.raises(ValueError):
        score_group([bad], scale=1)


def test_group_and_reference_require_the_same_complete_schema():
    valid = episode(x=[1, 2])
    for bad in [episode(y=[1, 2]), episode(x=[[1, 2], [3, 4]])]:
        with pytest.raises(ValueError, match="matching metrics"):
            score_group([valid, bad], scale=1)
        with pytest.raises(ValueError, match="matching metrics"):
            score_group([valid], reference=[bad], scale=1)
    with pytest.raises(ValueError, match="empty"):
        score_group([], scale=1)
    with pytest.raises(ValueError, match="empty"):
        score_group([valid], scale=1, reference=[])


@pytest.mark.parametrize("options", [
    {"scale": 0}, {"scale": -1}, {"scale": np.inf}, {"scale": np.nan},
    {"scale": True}, {"bonus_weight": -0.1}, {"bonus_weight": 1},
    {"bonus_weight": np.nan}, {"equal_episode_weight": "false"},
])
def test_invalid_configuration_is_rejected(options):
    with pytest.raises(ValueError):
        score_group([episode(x=[1, 2])], **{"scale": 1, **options})
