from types import SimpleNamespace

import numpy as np

from pathologist.grpo.reward import Trajectory
from pathologist.grpo.vlm_offline import classify_pair, comparisons, diagnostic_comparisons, event_decision, infer


def test_conditional_yes_probability_requires_mass_and_ambiguous_clips_do_not_mean_no():
    assert event_decision([.99, .1, .1], [.02, .8, .8]) == (None, None)
    assert event_decision([.1, .2, .15], [.8, .8, .8]) == (0, None)
    assert event_decision([.2, .98, .9], [.8, .8, .8]) == (1, 1)


def test_outcome_pair_definitions_do_not_confuse_faster_with_failure_quality():
    a = dict(success=0, duration=11., final_distance=.30)
    b = dict(success=0, duration=11., final_distance=.15)
    assert classify_pair(a, b) == ("both_failed_closer_finish", 1)
    assert classify_pair(a, dict(b, final_distance=.29)) is None
    assert classify_pair(a, dict(b, duration=10.)) is None
    assert classify_pair(a, dict(b, success=1)) == ("mixed", 1)
    assert classify_pair(dict(a, success=1, duration=5.), dict(b, success=1, duration=6.)) == (
        "both_succeeded_faster", 0)


def test_hybrid_only_uses_phase_ecod_for_two_confirmed_transport_clips():
    a = dict(event=1, phase_rarity=12., ecod_full=5., ecod_first_4s=7., max_eligible_margin=3.,
             reach_at_4=.04, close_object_displacement=.2)
    b = dict(a, ecod_full=3., phase_rarity=20.)
    assert comparisons(a, b)["ecod_full"] == 1
    assert comparisons(a, b)["qwen_event"] is None
    assert comparisons(a, b)["qwen_then_stage_ecod"] == 0
    assert comparisons(a, dict(b, event=None))["qwen_then_stage_ecod"] is None
    assert comparisons(a, dict(b, event=0))["qwen_then_stage_ecod"] == 0


def test_diagnostics_leave_no_movement_and_missing_goal_progress_unranked():
    ep = Trajectory(np.arange(7.), {"metric": np.arange(7.)}, 0)
    a = dict(early_movement_sec=None, goal_progress={3.75: .10, 6.: .25})
    b = dict(a, goal_progress={3.75: .15, 6.: None})
    result = diagnostic_comparisons([a, b], [ep, ep])
    assert result == dict(pair_pooled_full_ecod=None, pair_pooled_first_4s_ecod=None,
                          simulator_earlier_4cm_near_bowl=None,
                          **{"simulator_goal_progress_at_3.75s": 1, "simulator_goal_progress_at_6s": None})
    result = diagnostic_comparisons([dict(a, early_movement_sec=2.5), b], [ep, ep])
    assert result["simulator_earlier_4cm_near_bowl"] == 0


def test_infer_passes_upright_ordered_frames_and_only_three_windows(tmp_path):
    images = np.zeros((90, 2, 2, 3), dtype=np.uint8)
    images[:, 0, 0, 1] = np.arange(90)
    np.savez(tmp_path / "frames.npz", agentview_image=images)

    def score(clip, *, top_token_limit):
        np.testing.assert_array_equal(clip.frames[:, -1, -1, 1], np.arange(0, 80, 5))
        assert [x.indices for x in clip.windows] == [tuple(range(s, s + 8)) for s in (0, 4, 8)]
        assert [x.end_sec for x in clip.windows] == [1.75, 2.75, 3.75]
        assert top_token_limit == 0
        return SimpleNamespace(p_yes=np.array([.1, .95, .88]), yes_no_mass=np.array([.8, .9, .9]),
                               margin=np.array([-2., 3., 2.]), wall_sec=.1, gpu_sec=.05)

    vl = SimpleNamespace(Window=lambda *args: SimpleNamespace(**dict(zip(
        ("indices", "start_sec", "end_sec", "center_sec"), args))),
        LoadedEpisode=lambda _, frames, times, windows, load: SimpleNamespace(frames=frames, windows=windows))
    result = infer(tmp_path, SimpleNamespace(score=score), vl)
    assert result["event"] == 1 and result["first_positive_clip"] == 1
