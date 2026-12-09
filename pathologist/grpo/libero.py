"""Online LIBERO-Spatial adapter. Only ``make_env`` imports LIBERO.

``reset(init_state_id)`` returns a processor-ready 224x224 uint8 RGB image.
``step(natural_openvla_action)`` returns ``(next_rgb, simulator_success, done)``.
Use ``env.instruction`` as the task prompt. Do not crop/rotate the image again.
After termination, ``env.episode.features()`` returns ``(timestamps, metrics)``
for ``Trajectory(timestamps, metrics, episode.success)``. ``summary()`` returns
JSON-ready outcome/progress diagnostics; ``save(directory)`` persists features,
untrimmed telemetry, both command conventions, and lossless raw agentview RGB.
An episode remains valid when the same environment resets to another start.
"""

from __future__ import annotations

import io
import json
import operator
import pickle
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image


# Task 0 defaults for callers constructing episodes without the simulator.
TASK_NAME = "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate"
BOWL = "akita_black_bowl_1"
PLATE = "plate_1"
WARMUP = 3  # Three position differences for joint jerk; no synthetic leading zeros.
_DUMMY = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]


@dataclass(frozen=True)
class SpatialTask:
    index: int
    name: str
    bowl: str
    plate: str
    tabletop_progress: bool

    @classmethod
    def from_problem(cls, index, name, problem):
        # Use the predicate's arguments, not declaration order or the first
        # black bowl visible in the scene. The other bowl is a distractor.
        goals = problem["goal_state"]
        if len(goals) != 1 or len(goals[0]) != 3:
            raise ValueError(f"{name}: expected a single bowl-on-plate goal, got {goals}")
        predicate, bowl, plate = goals[0]
        if (predicate != "on" or bowl not in problem["objects"].get("akita_black_bowl", ())
                or plate not in problem["objects"].get("plate", ())):
            raise ValueError(f"{name}: expected a bowl-on-plate goal, got {goals}")
        # The existing proxy uses the settled bowl height as its table plane.
        # A legitimate descent from a raised support (or drawer) would count
        # as a drop, so only report it when both objects start on the table.
        on_table = {s[1] for s in problem["initial_state"] if len(s) == 3 and s[0] == "on"
                    and problem["regions"].get(s[2], {}).get("target") == "main_table"}
        return cls(index, name, bowl, plate, {bowl, plate} <= on_table)

    def metadata(self):
        return dict(suite="libero_spatial", task_id=self.index, task=self.name,
                    target_bowl=self.bowl, target_plate=self.plate,
                    progress_proxy="tabletop_bowl_to_plate" if self.tabletop_progress else None)


_TASK_ZERO = SpatialTask(0, TASK_NAME, BOWL, PLATE, True)


def libero_action(action):
    """Translate OpenVLA's natural 7-vector to OSC_POSE. Preserve the 0.5 tie."""
    command = np.array(action, dtype=np.float64, copy=True)
    if command.shape != (7,) or not np.isfinite(command).all():
        raise ValueError("expected one finite OpenVLA action of shape (7,)")
    command[-1] = -np.sign(2 * command[-1] - 1)
    return command


@lru_cache(maxsize=1)
def _crop_indices():
    # TF crop_and_resize uses normalized endpoints and aligns corners (unlike
    # cropping an integer-sized PIL rectangle). Scale is 90% of AREA.
    h = np.sqrt(np.float32(0.9))
    start = (np.float32(1) - h) / np.float32(2)
    axis = np.linspace(start * 223, (start + h) * 223, 224, dtype=np.float32)
    lo = np.floor(axis).astype(np.intp)
    return lo, lo + 1, (axis - lo.astype(np.float32))[:, None, None]


def policy_rgb(raw_rgb, center_crop=True):
    """OpenVLA image path, without requiring TensorFlow in the model process.

    Follow get_libero_image: rotate both axes, JPEG quality 95 with 4:2:0
    subsampling, antialiased Lanczos3 resize. The image_aug policy then uses the
    90%-area bilinear center crop. PIL's JPEG/Lanczos rounding may differ by a
    few intensity levels from the TF implementation.
    """
    raw = np.asarray(raw_rgb)
    if raw.ndim != 3 or raw.shape[2] != 3 or raw.dtype != np.uint8:
        raise ValueError("expected raw HxWx3 uint8 RGB camera observation")
    buf = io.BytesIO()
    Image.fromarray(raw[::-1, ::-1]).save(buf, "JPEG", quality=95, subsampling=2)
    buf.seek(0)
    with Image.open(buf) as image:
        rgb = np.asarray(image.resize((224, 224), getattr(Image, "Resampling", Image).LANCZOS))
    if not center_crop:
        return rgb.copy()
    lo, hi, a = _crop_indices()
    v = rgb.astype(np.float32) / np.float32(255)
    v = v[lo] + (v[hi] - v[lo]) * a
    v = v[:, lo] + (v[:, hi] - v[:, lo]) * a.transpose(1, 0, 2)
    # tf.image.convert_image_dtype(float32, uint8, saturate=True).
    return np.clip(v * np.float32(255.5), 0, 255).astype(np.uint8)


def _capture(env, obs, start_time, natural, command, success, reward, task):
    sim = env.sim
    timestamp = float(sim.data.time)
    row = {
        "timestamp_sec": timestamp - start_time,
        "sim_time_sec": timestamp,
        "sim_state": np.asarray(env.get_sim_state()).copy(),
        "success": bool(success),
        "reward": reward,
        # Both refer to the transition ENDING at this sample; no fictitious
        # action precedes the settled reset sample.
        "action": None if natural is None else np.array(natural, dtype=np.float64, copy=True),
        "command": None if command is None else np.array(command, copy=True),
    }
    for key in ("robot0_joint_pos", "robot0_joint_vel", "robot0_eef_pos",
                "robot0_eef_quat", "robot0_gripper_qpos", "robot0_gripper_qvel"):
        if key in obs:
            row[key] = np.asarray(obs[key]).copy()
    for name in (task.bowl, task.plate):
        body = env.env.obj_body_id[name]
        row[name + "_pos"] = np.array(sim.data.body_xpos[body], copy=True)
    site = env.robots[0].gripper.important_sites["grip_site"]
    for key, getter in (("eef_linear_velocity", "get_site_xvelp"),
                        ("eef_angular_velocity", "get_site_xvelr")):
        measure = getattr(sim.data, getter, None)
        if measure is not None:
            row[key] = np.array(measure(site), copy=True)
    return row


def _diff(values, times):
    """Right-endpoint finite differences on real, strictly increasing times."""
    dt = np.diff(times)
    return np.diff(values, axis=0) / dt.reshape((-1,) + (1,) * (values.ndim - 1))


def _flow(frames):
    import cv2

    # As in VisualFlowMetric: mean dense Farneback displacement in pixels.
    # Stride 1 here gives one observation per action rather than interpolating.
    prev = None
    result = []
    for rgb in frames:
        gray = cv2.cvtColor(cv2.resize(rgb, (128, 128)), cv2.COLOR_RGB2GRAY)
        if prev is not None:
            flow = cv2.calcOpticalFlowFarneback(prev, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            result.append(float(np.hypot(flow[..., 0], flow[..., 1]).mean()))
        prev = gray
    return np.asarray(result)


def _progress(records, times, task):
    """Independent task-space proxy, not part of either training reward.

    Includes a continuous approach component for attempts that never lift.
    Transport requires a prior lift near the grip, actual movement of the bowl,
    and a bowl not below the support surface; moving the plate toward a static
    bowl is not progress. Peak and terminal state are kept separately so a
    drop/failed recovery isn't mistaken for a good finish.
    """
    bowl = np.stack([r[task.bowl + "_pos"] for r in records])
    plate = np.stack([r[task.plate + "_pos"] for r in records])
    eef = np.stack([r["robot0_eef_pos"] for r in records])
    grip = np.linalg.norm(eef - bowl, axis=1)
    target = np.linalg.norm(bowl[:, :2] - plate[:, :2], axis=1)
    target_3d = np.linalg.norm(bowl - plate, axis=1)
    moved = np.linalg.norm(bowl[:, :2] - bowl[0, :2], axis=1)
    height = bowl[:, 2] - bowl[0, 2]
    reach = np.clip((grip[0] - grip - 0.005) / max(grip[0] - 0.075, 0.005), 0, 1)
    # Suppress settling jitter; a 3 cm lift near the grip counts as a lift.
    lift = np.clip((height - 0.005) / 0.025, 0, 1) * (grip < 0.12)
    lifted = np.maximum.accumulate(lift >= 1.0)
    above_table = height >= -0.02
    transfer = np.clip(np.minimum(target[0] - target, moved) / max(target[0] - 0.03, 0.01), 0, 1)
    transfer *= lifted & above_table
    near = lifted & above_table & (target_3d <= 0.05) & (moved >= 0.03)
    # Descending toward the plate is distinct from merely hovering over it.
    descent = np.clip((0.08 - target_3d) / 0.05, 0, 1)
    # Once transported, preserve approach/lift credit even after a correct
    # release. If the bowl falls away, progress falls rather than latching.
    current = (0.25 * np.maximum(reach, transfer) + 0.25 * np.maximum(lift, transfer)
               + 0.25 * transfer + 0.25 * transfer * descent) * above_table
    area = np.sum((current[1:] + current[:-1]) * 0.5 * np.diff(times))
    return {
        "progress": float(area / times[-1]) if times[-1] > 0 else float(current[0]),
        "progress_final": float(current[-1]), "progress_peak": float(current.max()),
        "min_grip_bowl_m": float(grip.min()), "max_bowl_lift_m": float(height.max()),
        "initial_bowl_plate_xy_m": float(target[0]), "min_bowl_plate_xy_m": float(target.min()),
        "final_bowl_plate_xy_m": float(target[-1]), "near_target_ever": bool(near.any()),
        "final_bowl_plate_3d_m": float(target_3d[-1]), "min_bowl_plate_3d_m": float(target_3d.min()),
        "lifted_ever": bool(lifted[-1]), "below_table_ever": bool((~above_table).any()),
        "lost_lift_away_from_plate": bool(np.any(lifted & (height <= 0.01) & ~near)),
        "max_bowl_displacement_m": float(np.linalg.norm(bowl - bowl[0], axis=1).max()),
        "eef_path_m": float(np.linalg.norm(np.diff(eef, axis=0), axis=1).sum()),
    }


@dataclass
class Episode:
    init_state_id: int
    instruction: str
    settle_steps: int
    center_crop: bool
    records: list = field(default_factory=list)
    frames: list = field(default_factory=list)  # RAW, unrotated uint8 agentview.
    termination: str = "in_progress"
    task: SpatialTask = _TASK_ZERO

    @property
    def success(self):
        return self.records[-1]["success"]

    @property
    def timestamps(self):
        """All observation times relative to the settled initial state, in seconds."""
        return np.asarray([r["timestamp_sec"] for r in self.records], dtype=np.float64)

    def summary(self):
        times = self.timestamps
        progress = _progress(self.records, times, self.task) if self.task.tabletop_progress else {}
        return dict(
            **self.task.metadata(), instruction=self.instruction,
            init_state_id=self.init_state_id, success=self.success, termination=self.termination,
            duration_s=float(times[-1]), steps=len(times) - 1, settle_steps=self.settle_steps,
            center_crop=self.center_crop, **progress,
        )

    def features(self):
        """Scorer grid and metric arrays; axis 1, if present, indexes components.

        For 7 Panda joints velocity_spike and motion_smoothness expose individual
        absolute joint velocities/jerks. action_discontinuity has two L2 groups
        (translation, rotation; gripper excluded). Stalling uses the overall
        motion norm; EEF features use Cartesian norms, not arbitrary world axes.
        Missing streams are omitted, never zero-filled; inconsistent availability
        or corrupt input raises. <2 valid grid samples cannot be integrated.
        """
        t = self.timestamps
        if not len(t) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
            raise ValueError("invalid or non-increasing simulation timestamps")
        n = len(t)
        metrics = {}

        def stream(key, start=0):
            rows = [r.get(key) for r in self.records[start:]]
            if not rows or all(x is None for x in rows):
                return None
            if any(x is None for x in rows):
                raise ValueError(f"intermittent telemetry: {key}")
            x = np.asarray(rows, dtype=np.float64)
            if x.ndim != 2 or not np.isfinite(x).all():
                raise ValueError(f"invalid telemetry: {key}")
            return x

        def add(name, values, start):
            metrics[name] = values[max(0, WARMUP - start):]

        q = stream("robot0_joint_pos")
        qd = stream("robot0_joint_vel")
        fingers = stream("robot0_gripper_qpos")
        if q is not None:
            dq = _diff(q, t)
            jerk = _diff(_diff(dq, t[1:]), t[2:])
            add("motion_smoothness", np.abs(jerk), 3)
            motion = dq if fingers is None else np.column_stack((dq, _diff(fingers, t)))
            add("stalling", np.linalg.norm(motion, axis=1), 1)
        if qd is not None:
            add("velocity_spike", np.abs(qd), 0)
        for key, kind, motion in (("eef_linear_velocity", "linear", "translational"),
                                  ("eef_angular_velocity", "angular", "rotational")):
            v = stream(key)
            if v is not None:
                speed = np.linalg.norm(v, axis=1)
                add(f"eef_{kind}_velocity_spike", speed, 0)
                add(f"eef_{motion}_stalling", speed, 0)
                jerk = _diff(_diff(v, t), t[1:])
                add("eef_" + ("translational" if kind == "linear" else "angular") + "_jerk",
                    np.linalg.norm(jerk, axis=1), 2)
        if fingers is not None:
            if fingers.shape[1] != 2:
                raise ValueError("Panda aperture requires both opposed finger joint positions")
            aperture = fingers[:, 0] - fingers[:, 1]
            add("gripper_aperture_speed", np.abs(_diff(aperture, t)), 1)
        cmd = stream("command", start=1)
        if cmd is not None:
            delta = np.diff(cmd, axis=0)
            add("action_discontinuity", np.column_stack((
                np.linalg.norm(delta[:, :3], axis=1), np.linalg.norm(delta[:, 3:6], axis=1))), 2)
        if self.frames:
            if len(self.frames) != n:
                raise ValueError("RGB frames and telemetry are not aligned")
            add("visual_flow", _flow(self.frames), 1)
        grid = t[WARMUP:]
        if any(len(x) != len(grid) or not np.isfinite(x).all() for x in metrics.values()):
            raise ValueError("nonfinite or misaligned metric")
        return grid, metrics

    def save(self, directory, *, features=None):
        """Save trajectory.npz (features + raw state/commands), frames.npz, episode.json.

        Pass a computed ``features()`` result to avoid repeating optical flow.
        Frame/raw row i is the policy input for command i, stored at action[i];
        raw row i+1 is the result. No action padding or pickle/object arrays.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        grid, metrics = self.features() if features is None else features
        arrays = {"timestamps": grid, "success": np.bool_(self.success),
                  **{"metric__" + k: v for k, v in metrics.items()}}
        for key in self.records[0]:
            start = 1 if key in {"action", "command", "reward"} else 0
            rows = [r[key] for r in self.records[start:]]
            arrays["raw__" + key] = np.asarray(rows)
        np.savez_compressed(directory / "trajectory.npz", **arrays)
        np.savez_compressed(directory / "frames.npz", agentview_image=np.stack(self.frames))
        (directory / "episode.json").write_text(json.dumps(self.summary(), indent=2, allow_nan=False) + "\n")


class SpatialEnv:
    def __init__(self, backend, initial_states, instruction, max_steps, settle_steps, center_crop,
                 *, task=_TASK_ZERO):
        self._env = backend
        self._initial_states = initial_states
        self.instruction = instruction
        self.task = task
        self.num_init_states = len(initial_states)
        self.max_steps = max_steps
        self.settle_steps = settle_steps
        self.center_crop = center_crop
        self.episode = None
        # LIBERO appends a property sampler for every open/close fixture on
        # every hard reset without clearing the previous list. A seed alone
        # cannot reproduce the settled drawer: each extra sampler consumes
        # RNG before placement of the fixed cabinet (not part of qpos/qvel).
        # Preserve *fresh-environment* behavior, even after other rollouts.
        self._initial_properties = tuple(backend.env.object_property_initializers)

    def reset(self, init_state_id):
        idx = operator.index(init_state_id)
        if not 0 <= idx < self.num_init_states:
            raise IndexError(f"init_state_id must be in [0, {self.num_init_states})")
        self.episode = None
        # Upstream LIBERO.seed uses process-global NumPy. Keep policy sampling
        # independent of resets while ensuring identical benchmark starts.
        rng = np.random.get_state()
        try:
            self._env.env.object_property_initializers[:] = self._initial_properties
            self._env.seed(0)
            self._env.reset()
            obs = self._env.set_init_state(np.array(self._initial_states[idx], copy=True))
            for _ in range(self.settle_steps):
                obs, _, done, _ = self._env.step(_DUMMY)
                if done or self._env.check_success():
                    raise RuntimeError("episode terminated during pre-policy settling")
        finally:
            np.random.set_state(rng)
        self._start_time = float(self._env.sim.data.time)
        ep = Episode(idx, self.instruction, self.settle_steps, self.center_crop, task=self.task)
        success = self._env.check_success()
        if success:
            raise RuntimeError("requested start is already successful")
        raw = np.array(obs["agentview_image"], copy=True)
        ep.records.append(_capture(self._env, obs, self._start_time, None, None, success, None, ep.task))
        ep.frames.append(raw)
        self.episode = ep
        return policy_rgb(raw, self.center_crop)

    def step(self, action):
        ep = self.episode
        if ep is None or ep.termination != "in_progress":
            raise RuntimeError("call reset(init_state_id) before stepping")
        command = libero_action(action)
        obs, reward, raw_done, _ = self._env.step(command.tolist())
        success = bool(self._env.check_success())  # Never infer from reward, timeout, or done.
        ep.records.append(_capture(self._env, obs, self._start_time, action, command, success,
                                   float(reward), ep.task))
        raw = np.array(obs["agentview_image"], copy=True)
        ep.frames.append(raw)
        if success:
            ep.termination = "success"
        elif raw_done:
            ep.termination = "simulator_done"
        elif len(ep.records) - 1 >= self.max_steps:
            ep.termination = "horizon"
        return policy_rgb(raw, self.center_crop), success, ep.termination != "in_progress"

    def close(self):
        self._env.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def make_env(*, task_index=0, max_steps=220, settle_steps=10, center_crop=True, render_gpu_device_id=-1):
    """Open one task in the default LIBERO-Spatial benchmark order, with 20 Hz OSC_POSE.

    Select MuJoCo's GL backend externally, e.g. MUJOCO_GL=egl before import.
    No process-wide environment or model/device configuration is changed here.
    """
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from libero.libero.envs.bddl_utils import robosuite_parse_problem

    max_steps, settle_steps = operator.index(max_steps), operator.index(settle_steps)
    if max_steps < 1 or settle_steps < 0:
        raise ValueError("max_steps must be positive and settle_steps nonnegative")
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    task_index = operator.index(task_index)
    if not 0 <= task_index < suite.get_num_tasks():
        raise IndexError(f"task_index must be in [0, {suite.get_num_tasks()})")
    task = suite.get_task(task_index)
    bddl_path = suite.get_task_bddl_file_path(task_index)
    spatial_task = SpatialTask.from_problem(task_index, task.name, robosuite_parse_problem(bddl_path))
    try:
        states = suite.get_task_init_states(task_index)
    except pickle.UnpicklingError as exc:
        # Torch >= 2.6 defaults to weights_only; the official .pruned_init is
        # a pickled NumPy array, not weights. Only load the bundled benchmark
        # asset (not an arbitrary caller-supplied path); no global torch patch.
        if "Weights only load failed" not in str(exc):
            raise
        import torch
        path = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
        states = torch.load(path, map_location="cpu", weights_only=False)
    backend = OffScreenRenderEnv(
        bddl_file_name=bddl_path, camera_names=["agentview"],
        camera_heights=256, camera_widths=256, control_freq=20, hard_reset=True,
        horizon=max_steps + settle_steps, render_gpu_device_id=render_gpu_device_id,
    )
    return SpatialEnv(backend, states, task.language, max_steps, settle_steps, center_crop, task=spatial_task)
