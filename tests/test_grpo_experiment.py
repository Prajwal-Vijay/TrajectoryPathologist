import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from pathologist.grpo.experiment import freeze_config, one_group, rate_calibration, schedule, train_arm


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
            outcomes = np.array([False] * steps + [bool(i)])
            np.savez(dest / "trajectory.npz", timestamps=[0, 1, 2, 3], metric__stalling=np.arange(4) + i,
                     raw__success=outcomes)
            np.savez(dest / "frames.npz", agentview_image=np.zeros((steps+1, 2, 2, 3), dtype=np.uint8))
            tok = np.full((steps, 1), i)
            np.savez(dest / "policy.npz", tokens=tok, old_logps=self.log_prob([], tok).detach().numpy())
            rec.append({"success": bool(i), "duration_s": steps, "progress": i / 2})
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
