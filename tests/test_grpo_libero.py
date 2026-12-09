"""LIBERO adapter regressions; the real-backend test also runs under LIBERO's Python 3.8."""
from __future__ import annotations

import hashlib
import json
from unittest.mock import Mock, patch

import numpy as np
import pytest

from pathologist.grpo.libero import BOWL, PLATE, Episode, SpatialTask, libero_action, make_env, policy_rgb


@pytest.mark.parametrize(("natural", "command"), [(0, 1), (.499, 1), (.5, 0), (.501, -1), (1, -1)])
def test_gripper_matches_openvla_reference(natural, command):
    a = np.array([-.8, -.3, 0, .1, .2, .7, natural])
    out = libero_action(a)
    np.testing.assert_array_equal(out[:-1], a[:-1])
    assert out[-1] == command and a[-1] == natural


def test_policy_rgb_rotates_both_axes_without_swapping_channels():
    raw = np.zeros((256, 256, 3), dtype=np.uint8)
    raw[:128, :128, 0] = 240
    raw[128:, :128, 2] = 150
    for crop in [False, True]:
        rgb = policy_rgb(raw, center_crop=crop)
        assert rgb.shape == (224, 224, 3) and rgb.dtype == np.uint8
        np.testing.assert_allclose(rgb[-30, -30], [240, 0, 0], atol=2)
        np.testing.assert_allclose(rgb[30, -30], [0, 0, 150], atol=2)
        np.testing.assert_allclose(rgb[-30, 30], 0, atol=2)


def _analytic_episode():
    ep = Episode(0, "test", 10, True)
    dirs = np.arange(1, 8)
    for i, t in enumerate(np.arange(6) * .05):
        arm = np.array([t**2, 0., 0.])
        cmd = np.r_[i, 0, 0, 0, -2*i, 0, (-1)**i]
        ep.records.append({
            "timestamp_sec": t, "robot0_joint_pos": t**3 * dirs, "robot0_joint_vel": 3*t**2 * dirs,
            "eef_linear_velocity": arm, "eef_angular_velocity": 2*arm, "command": cmd if i else None,
            "robot0_gripper_qpos": np.array([.01 + .02*t, -.01 - .02*t]),
        })
        frame = np.zeros((128, 128, 3), np.uint8)
        frame[35:60, 35+i:60+i] = 220
        ep.frames.append(frame)
    return ep


def test_features_use_real_dt_and_common_terminal_grid():
    ep = _analytic_episode()
    t, m = ep.features()
    np.testing.assert_allclose(t, [.15, .20, .25])
    assert all(v.shape[0] == 3 for v in m.values()) and len(m) == 12
    np.testing.assert_allclose(m["motion_smoothness"], np.tile(6*np.arange(1, 8), (3, 1)))
    np.testing.assert_allclose(m["velocity_spike"], 3*t[:, None]**2 * np.arange(1, 8))
    np.testing.assert_allclose(m["eef_translational_jerk"], 2)
    np.testing.assert_allclose(m["eef_angular_jerk"], 4)
    np.testing.assert_allclose(m["eef_rotational_stalling"], 2*t**2)
    np.testing.assert_allclose(m["gripper_aperture_speed"], .04)
    np.testing.assert_allclose(m["action_discontinuity"], [[1, 2]]*3)
    assert np.all(m["visual_flow"] > 0) and "audio_spectral_flux" not in m
    assert "progress" not in m and "success" not in m


def test_missing_streams_not_fabricated_and_short_episode_not_padded():
    ep = _analytic_episode()
    ep.frames.clear()
    for r in ep.records:
        del r["eef_linear_velocity"]
    _, m = ep.features()
    assert not {"visual_flow", "eef_linear_velocity_spike", "eef_translational_jerk",
                "eef_translational_stalling"} & set(m)
    del ep.records[-1]["robot0_joint_vel"]
    with pytest.raises(ValueError, match="intermittent"):
        ep.features()
    ep.records = ep.records[:2]
    t, m = ep.features()
    assert not len(t) and all(not len(v) for v in m.values())
    ep.records[1]["timestamp_sec"] = 0
    with pytest.raises(ValueError, match="timestamps"):
        ep.features()


def _scene(path, success=False):
    ep = Episode(7, "test", 10, True)
    for i, (gx, gz, bx, bz, px) in enumerate(path):
        ep.records.append({
            "timestamp_sec": i * .05, "success": success and i == len(path)-1,
            "robot0_eef_pos": [gx, 0, gz], BOWL+"_pos": [bx, 0, bz], PLATE+"_pos": [px, 0, 1.],
        })
    return ep.summary()


def test_independent_progress_distinguishes_approach_transport_release_and_drop():
    start = (-.2, 1.2, 0, 1., .12)
    approach = (0, 1.05, 0, 1., .12)
    lift = (0, 1.09, 0, 1.05, .12)
    hover = (.12, 1.22, .12, 1.18, .12)
    place = (.12, 1.20, .12, 1.005, .12)
    dropped = (0, 1.2, 0, .8, .12)
    stationary = _scene([start]*5)
    reached = _scene([start, approach, approach, approach, approach])
    failed = _scene([start, approach, lift, hover, dropped])
    successful = _scene([start, approach, lift, hover, place], success=True)
    fast = _scene([start, lift, place, place], success=True)
    assert stationary["progress"] == 0 < reached["progress"] < failed["progress"]
    assert successful["progress"] > failed["progress"] and fast["progress"] > successful["progress"]
    assert failed["lifted_ever"] and failed["lost_lift_away_from_plate"] and failed["below_table_ever"]
    assert not failed["near_target_ever"] and failed["progress_final"] == 0
    assert successful["near_target_ever"] and successful["progress_final"] == 1
    # Neither a moving plate nor a target bowl picked up by nobody earns lift/transport.
    assert _scene([start, (-.2, 1.2, 0, 1., 0)])["progress_final"] == 0
    assert not _scene([start, (-.3, 1.3, .12, 1.05, .12)])["lifted_ever"]
    assert _scene([start, approach, lift, hover, place])["progress"] == successful["progress"]


def test_progress_tracks_goal_bowl_even_when_distractor_is_listed_first():
    other = "akita_black_bowl_2"
    problem = {
        "objects": {"akita_black_bowl": [BOWL, other], "plate": [PLATE]},
        "goal_state": [["on", other, PLATE]], "regions": {"r": {"target": "main_table"}},
        "initial_state": [["on", BOWL, "r"], ["on", other, "r"], ["on", PLATE, "r"]],
    }
    task = SpatialTask.from_problem(2, "second_bowl", problem)
    ep = Episode(3, "pick the second bowl", 10, True, task=task)
    ep.records.append({"timestamp_sec": 0., "success": False, "robot0_eef_pos": [0., 0., 0.],
                       BOWL+"_pos": [1., 0., 0.], other+"_pos": [0., 0., 0.], PLATE+"_pos": [2., 0., 0.]})
    summary = ep.summary()
    assert (summary["task_id"], summary["task"], summary["target_bowl"]) == (2, "second_bowl", other)
    assert summary["initial_bowl_plate_xy_m"] == 2.
    # A distractor on the table doesn't make a drawer start a tabletop start.
    problem["initial_state"][1] = ["in", other, "drawer"]
    ep.task = SpatialTask.from_problem(3, "drawer", problem)
    assert ep.summary()["progress_proxy"] is None and "progress" not in ep.summary()


@pytest.mark.parametrize("selection", [{}, {"task_index": 7}])
def test_backend_forwards_task_selection_and_uses_worker_prompt(selection):
    pytest.importorskip("torch")
    from pathologist.grpo.backend import Backend

    with patch("pathologist.grpo.backend.OpenVLAPolicy.from_pretrained") as load, \
            patch("pathologist.grpo.backend.Workers") as workers:
        load.return_value.named_parameters.return_value = [("adapter", Mock(requires_grad=True))]
        workers.return_value.instruction = "prompt supplied by selected task"
        cfg = dict(group_size=2, seed=1, horizon=5, checkpoint="test", temperature=1., **selection)
        with Backend(cfg) as backend:
            workers.assert_called_once_with(2, 5, task_index=selection.get("task_index", 0))
            assert backend.prompt == workers.return_value.instruction
            backend.log_prob("frames", "tokens")
            load.return_value.log_prob.assert_called_once_with("frames", backend.prompt, "tokens", temperature=1.)


def test_every_installed_spatial_definition_and_state_selection(monkeypatch):
    benchmark = pytest.importorskip("libero.libero.benchmark")
    from libero.libero import envs

    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    build = Mock()
    build.return_value.env.object_property_initializers = []
    monkeypatch.setattr(envs, "OffScreenRenderEnv", build)
    monkeypatch.setattr(type(suite), "get_task_init_states", lambda self, i: [i])
    for i in range(suite.get_num_tasks()):
        with make_env(task_index=i) as env:
            task = suite.get_task(i)
            assert (env.task.index, env.task.name, env.instruction) == (i, task.name, task.language)
            assert env._initial_states == [i]
            assert build.call_args.kwargs["bddl_file_name"] == suite.get_task_bddl_file_path(i)
            assert (env.task.bowl, env.task.plate) == (BOWL, PLATE)
            assert env.task.tabletop_progress == (i in {0, 1, 2, 6, 8})
    for i in (-1, suite.get_num_tasks()):
        with pytest.raises(IndexError, match="task_index"):
            make_env(task_index=i)


def test_drawer_hard_resets_match_fresh_start_after_other_rollouts():
    pytest.importorskip("libero.libero.benchmark")
    with make_env(task_index=4) as env:
        image = env.reset(20)
        settled = env.episode.records[0]["sim_state"].copy()
        env.step([0, 0, 0, 0, 0, 0, 1])
        env.reset(26)
        assert not np.array_equal(settled, env.episode.records[0]["sim_state"])
        np.testing.assert_array_equal(env.reset(20), image)
        np.testing.assert_array_equal(env.episode.records[0]["sim_state"], settled)


@pytest.mark.parametrize("task_index,table_start", [(1, True), (4, False)])
def test_real_worker_selected_task_and_raw_streams(task_index, table_start, tmp_path):
    benchmark = pytest.importorskip("libero.libero.benchmark")
    from pathologist.grpo.sim_worker import Workers

    task = benchmark.get_benchmark_dict()["libero_spatial"]().get_task(task_index)
    workers = Workers(1, 5, task_index=task_index)
    try:
        assert workers.instruction == task.language
        workers.send(0, "reset", 2)
        frame, digest = workers.receive(0)
        for i in range(5):
            workers.send(0, "step", [0, 0, 0, 0, 0, 0, 1])
            _, success, done = workers.receive(0)
            assert not success and done == (i == 4)
        workers.send(0, "save", str(tmp_path))
        summary = workers.receive(0)
    finally:
        workers.close()
    for metadata in (workers.provenance, summary, json.loads((tmp_path/"episode.json").read_text())):
        assert (metadata["task_id"], metadata["task"], metadata["instruction"]) == (
            task_index, task.name, task.language)
        assert (metadata["target_bowl"], metadata["target_plate"]) == (BOWL, PLATE)
        assert (metadata["progress_proxy"] is not None) == table_start
    assert ("progress" in summary) == table_start and summary["init_state_id"] == 2
    with np.load(tmp_path/"trajectory.npz", allow_pickle=False) as data:
        assert hashlib.sha256(data["raw__sim_state"][0].tobytes()).hexdigest() == digest
        assert data["raw__" + BOWL + "_pos"].shape == data["raw__" + PLATE + "_pos"].shape == (6, 3)
        assert sum(k.startswith("metric__") for k in data) == 12 and "metric__visual_flow" in data
    with np.load(tmp_path/"frames.npz", allow_pickle=False) as data:
        raw = data["agentview_image"]
        assert raw.shape == (6, 256, 256, 3) and raw[0, ::-1, ::-1].tobytes() == frame


def test_real_libero_reset_metrics_serialization_and_predicate(tmp_path):
    # Optional only because the repository's ordinary metrics environment does
    # not require MuJoCo/LIBERO. Exercise with MUJOCO_GL=egl in its runtime.
    pytest.importorskip("libero.libero.benchmark")
    with make_env(max_steps=6) as env:
        with pytest.raises(IndexError):
            env.reset(-1)
        rgb = env.reset(0)
        ep = env.episode
        state = ep.records[0]["sim_state"].copy()
        for i in range(6):
            _, y, done = env.step([0, 0, 0, 0, 0, 0, 1])
            assert not y and done == (i == 5)
        assert ep.termination == "horizon" and not ep.success
        assert ep.summary()["progress"] == 0  # Genuine no-op fail, not merely a short episode.
        with pytest.raises(RuntimeError, match="reset"):
            env.step([0]*7)
        grid, m = ep.features()
        assert len(m) == 12 and len(grid) == 4
        ep.save(tmp_path, features=(grid, m))
        with np.load(tmp_path/"trajectory.npz", allow_pickle=False) as data:
            assert not data["success"] and data["raw__sim_state"].shape[0] == 7
            np.testing.assert_allclose(data["timestamps"], [.15, .20, .25, .30])
            np.testing.assert_allclose(data["raw__command"][:, -1], -np.ones(6))
            np.testing.assert_allclose(data["raw__action"][:, -1], np.ones(6))
            np.testing.assert_allclose(data["metric__motion_smoothness"], m["motion_smoothness"])
        with np.load(tmp_path/"frames.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["agentview_image"][0], ep.frames[0])
        assert json.loads((tmp_path/"episode.json").read_text())["termination"] == "horizon"
        env.reset(1)
        assert not np.array_equal(state, env.episode.records[0]["sim_state"])
        np.testing.assert_array_equal(env.reset(0), rgb)
        np.testing.assert_array_equal(env.episode.records[0]["sim_state"], state)
        assert ep is not env.episode and len(ep.records) == 7
        # A controlled predicate test, not a purported policy success: drop the
        # target bowl a few cm above the plate. XY proximity alone isn't success.
        backend = env._env
        joint = backend.env.get_object(BOWL).joints[0]
        pose = backend.sim.data.get_joint_qpos(joint).copy()
        pose[:3] = env.episode.records[0][PLATE+"_pos"] + [0, 0, .07]
        backend.sim.data.set_joint_qpos(joint, pose)
        backend.sim.forward()
        assert not backend.check_success()
        for _ in range(6):
            _, y, done = env.step([0, 0, 0, 0, 0, 0, 1])
            assert y == backend.check_success()
            if done:
                break
        assert y and env.episode.termination == "success"
