import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from pathologist.grpo.experiment import freeze_config, load_episode, one_group, rate_calibration, schedule, train_arm
from pathologist.grpo.metric_profile import REDUCED_LIBERO_METRICS


class FixtureBackend:
    """Tiny token policy and recorded transitions, only for persistence tests."""

    def __init__(self):
        self.param = torch.nn.Parameter(torch.zeros(2))
        self.calls = []

    def collect(self, folder, init_id, seed, horizon, *, training):
        self.calls.append((init_id, seed))
        rec = []
        for i in range(2):
            dest = folder / "rollouts" / str(i)
            dest.mkdir(parents=True)
            steps = 4
            y = getattr(self, "fixed_outcome", bool(i) and init_id not in getattr(self, "homogeneous_ids", ()))
            outcomes = np.array([False] * steps + [y])
            metrics = {"metric__" + k: np.arange(4) + i for k in (*REDUCED_LIBERO_METRICS, "visual_flow")}
            np.savez(dest / "trajectory.npz", timestamps=[0, 1, 2, 3], **metrics,
                     raw__success=outcomes)
            np.savez(dest / "frames.npz", agentview_image=np.zeros((steps+1, 2, 2, 3), dtype=np.uint8))
            tok = np.full((steps, 1), i)
            np.savez(dest / "policy.npz", tokens=tok, old_logps=self.log_prob([], tok).detach().numpy())
            rec.append({"success": y, "duration_s": steps, "progress": i / 2})
        return rec

    def log_prob(self, frames, tokens):
        return self.param.log_softmax(0)[torch.as_tensor(tokens)]

    def parameters(self):
        return [self.param]

    def snapshot(self):
        return {"x": self.param.detach().clone()}

    def restore(self, state):
        with torch.no_grad():
            self.param.copy_(state["x"])


def test_resume_preserves_policy_and_does_not_repeat_updates(tmp_path):
    sched = schedule([40], [0], [20], 2, 17)
    cfg = dict(lr=.01, bonus_weight=.1, group_size=2, horizon=4, task_index=0,
               steps_per_episode=4, epochs=2, microbatch=3)
    first = FixtureBackend()
    train_arm(tmp_path, first, "ecod", cfg, sched, 1)
    assert first.param[1] > first.param[0]
    assert len(first.calls) == 3
    result = json.loads((tmp_path / "ecod/result.json").read_text())
    assert result == dict(held_out_successes=1, held_out_episodes=2, optimizer_steps=4, train_rollouts=4)
    second = FixtureBackend()
    train_arm(tmp_path, second, "ecod", cfg, sched, 1)
    assert not second.calls
    torch.testing.assert_close(first.param, second.param)


def test_never_reuse_calibration_start_or_stale_run(tmp_path):
    with pytest.raises(ValueError, match="overlap"):
        schedule([1], [1], [2], 2, 3)
    path = tmp_path / "config.json"
    freeze_config(path, {"seed": 1})
    freeze_config(path, {"seed": 1})
    with pytest.raises(ValueError, match="parameters changed"):
        freeze_config(path, {"seed": 2})


def test_rate_arm_calibrates_from_scored_time_and_never_uses_full_duration(tmp_path):
    sched = schedule([40], [0], [20], 1, 17)
    cfg = dict(lr=.01, bonus_weight=.1, group_size=2, horizon=4, task_index=0,
               steps_per_episode=4, epochs=1, microbatch=2, cal_ids=[40])
    backend = FixtureBackend()
    init, seed = sched["calibration"][0]
    cal = one_group(backend, tmp_path / "calibration/group000", phase="calibration", arm="calibration",
                    cfg=cfg, init_id=init, seed=seed, index=0, step=0, scale=1)
    scale = rate_calibration(tmp_path, cfg, sched)
    assert scale == pytest.approx(np.median([e["area"] / 3 for e in cal["episodes"]]))
    train_arm(tmp_path, backend, "ecod_rate", cfg, sched, scale)
    g = json.loads((tmp_path / "ecod_rate/train/group000/group.json").read_text())
    assert g["rarity_measure"] == "per_second"
    for row in g["episodes"]:
        assert row["duration_s"] == 4 and row["scored_duration_s"] == 3
        assert row["quality"] == pytest.approx(scale / (scale + row["area"] / 3))
        assert row["reward"] == pytest.approx(int(row["success"]) + .1 * row["quality"])


@pytest.mark.parametrize("homogeneous,attempts,accepted", [({0, 2}, 2, 1), ({0, 1, 2}, 3, 0)])
def test_refill_or_exhaust_cap_and_resume(tmp_path, homogeneous, attempts, accepted):
    sched = schedule([40], [0, 1, 2], [20], 3, 17)
    cfg = dict(lr=.01, bonus_weight=.1, group_size=2, horizon=4, task_index=4, metric_profile="reduced",
               steps_per_episode=4, epochs=2, microbatch=2, mixed_group_target=1)
    runner = FixtureBackend()
    runner.homogeneous_ids = homogeneous
    train_arm(tmp_path, runner, "ecod", cfg, sched, 1)
    dest = tmp_path / "ecod"
    result = json.loads((dest / "result.json").read_text())
    assert result["train_rollouts"] == 2 * attempts
    assert result["accepted_mixed_groups"] == accepted and result["optimizer_steps"] == 2 * accepted
    assert result["target_reached"] == bool(accepted)
    group = json.loads((dest / "train/group000/group.json").read_text())
    assert group["reward_metrics"] == sorted(REDUCED_LIBERO_METRICS)
    episode = dest / "train/group000/rollouts/0"
    assert "visual_flow" in load_episode(episode).metrics  # raw archives still support other profiles
    assert "visual_flow" not in load_episode(episode, "reduced").metrics
    second = FixtureBackend()
    train_arm(tmp_path, second, "ecod", cfg, sched, 1)
    assert not second.calls and json.loads((dest / "result.json").read_text()) == result


def test_rank_arm_records_effective_weight_and_rejects_unsafe_group_before_collection(tmp_path):
    kwargs = dict(phase="train", arm="ecod_rate_rank", init_id=0, seed=7, index=0, step=0, scale=10.)
    cfg = dict(group_size=2, horizon=4, task_index=0, metric_profile="reduced", bonus_weight=.1)
    runner = FixtureBackend()
    group = one_group(runner, tmp_path / "ok", cfg=cfg, **kwargs)
    assert (group["bonus_mode"], group["rarity_measure"], group["rank_step"], group["lamb"]) == (
        "rank", "per_second", .1, .2)
    assert [e["rank_in_outcome"] for e in group["episodes"]] == [1, 1]
    assert [e["reward"] for e in group["episodes"]] == pytest.approx([.1, 1.1])
    with pytest.raises(ValueError, match="fewer than 10"):
        one_group(runner, tmp_path / "bad", cfg={**cfg, "group_size": 10}, **kwargs)
    assert len(runner.calls) == 1


@pytest.mark.parametrize("outcome", (False, True))
def test_keep_all_rank_updates_from_homogeneous_real_outcome_and_charges_binary_draw(tmp_path, outcome):
    sched = schedule([40], [0], [20], 1, 37)
    cfg = dict(lr=.01, bonus_weight=.1, group_size=2, horizon=4, task_index=4, metric_profile="reduced",
               steps_per_episode=4, epochs=2, microbatch=2, control_rarity_measure="per_second")
    for arm in ("ecod_rate_rank_all", "binary_all"):
        backend = FixtureBackend()
        backend.fixed_outcome = outcome
        train_arm(tmp_path, backend, arm, cfg, sched, 1)
        dest = tmp_path / arm
        g = json.loads((dest / "train/group000/group.json").read_text())
        assert g["rarity_measure"] == "per_second"
        assert {e["success"] for e in g["episodes"]} == {outcome}
        result = json.loads((dest / "result.json").read_text())
        update = json.loads((dest / "train/group000/update.json").read_text())
        assert result["train_rollouts"] == 2
        if arm == "binary_all":
            assert update["skipped"] == "constant_reward" and result["optimizer_steps"] == 0
        else:
            assert sorted(e["rank_in_outcome"] for e in g["episodes"]) == [1, 2]
            assert sorted(e["reward"] for e in g["episodes"]) == pytest.approx([int(outcome)+.1, int(outcome)+.2])
            assert update["skipped"] is None and result["optimizer_steps"] == 2
