"""Write small REASSEMBLE-format .h5 files for testing the pipeline end to end.

The data are synthetic and only exercise the code. During insert/remove the
arm barely moves (so the camera image hardly changes) while force/torque shows
stick-slip spikes, and some inserts jam. Results on these files say nothing
about real robots.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

ACTIONS = ("pick", "place", "insert", "remove")


def _render(ee: np.ndarray, grip: float, size: int = 64) -> np.ndarray:
    img = np.full((size, size, 3), 30, np.uint8)
    img[40:52, 8:20] = (90, 90, 160)  # static object on the board
    cx, cy = (np.clip(ee, -1, 1) * 0.4 * size + size / 2).astype(int)
    half = 3 + int(3 * grip)
    img[max(cy - half, 0):cy + half, max(cx - half, 0):cx + half] = (230, 230, 230)
    return img


def make_file(path: Path, rng: np.random.Generator, n_segments: int, robot_hz=50.0, cam_hz=10.0) -> None:
    import cv2
    import h5py

    t0 = 1000.0
    times, q, qd, grip, force, torque, segs = [], [], [], [], [], [], []
    joint = rng.normal(0, 0.3, 7)
    g = 1.0
    t = 0.0
    dt = 1.0 / robot_hz
    proj = rng.normal(0, 0.6, (2, 7))
    for s in range(n_segments):
        action = ACTIONS[s % 4] if rng.random() > 0.15 else ACTIONS[rng.integers(4)]
        start = t
        target = rng.normal(0, 0.4, 7)
        approach = rng.uniform(2.0, 3.5)
        act = rng.uniform(2.5, 4.0)
        jam = action == "insert" and rng.random() < 0.25
        f_state = np.zeros(3)
        low = [("Approach", start, start + approach, True)]
        steps = int((approach + act) / dt)
        for k in range(steps):
            in_act = k * dt >= approach
            prev = joint.copy()
            if not in_act:
                joint += 0.08 * (target - joint) + rng.normal(0, 0.003, 7)
                f_state *= 0.8
            elif action in ("pick", "place"):
                joint += rng.normal(0, 0.002, 7)
                g += ((0.0 if action == "pick" else 1.0) - g) * 0.15
                f_state = 0.8 * f_state + rng.normal(0, 0.3, 3) + np.array([0, 0, 1.0 if action == "pick" else 0])
            else:  # insert / remove: almost no visible motion, contact forces evolve
                joint += 0.0015 * (1 if action == "insert" else -1) + rng.normal(0, 0.0008, 7)
                drive = np.array([0, 0, -4.0 if action == "insert" else 3.0])
                slip = rng.normal(0, 6.0, 3) if rng.random() < 0.06 else 0.0
                f_state = 0.9 * f_state + 0.1 * drive + slip + rng.normal(0, 0.2, 3)
                if jam and k * dt > approach + act * 0.5:
                    f_state += np.array([0, 0, -2.5]) + rng.normal(0, 1.5, 3)
            times.append(t0 + t)
            q.append(joint.copy())
            qd.append((joint - prev) / dt)
            grip.append([g * 0.04, g * 0.04])
            force.append(f_state + rng.normal(0, 0.05, 3))
            torque.append(0.1 * np.cross(np.array([0, 0, 0.1]), f_state) + rng.normal(0, 0.01, 3))
            t += dt
        verb = {"pick": "Grasp", "place": "Release", "insert": "Insert", "remove": "Pull"}[action]
        low.append((verb, start + approach, t, not jam))
        segs.append((f"{action.capitalize()} part {s}", start, t, not jam, low))

    times = np.array(times)
    q, qd = np.array(q), np.array(qd)
    cam_times = np.arange(times[0], times[-1], 1.0 / cam_hz)
    idx = np.searchsorted(times, cam_times).clip(0, len(times) - 1)
    with tempfile.NamedTemporaryFile(suffix=".mp4") as tmp:
        writer = cv2.VideoWriter(tmp.name, cv2.VideoWriter_fourcc(*"mp4v"), cam_hz, (64, 64))
        for i in idx:
            writer.write(_render(np.tanh(proj @ q[i]), grip[i][0] / 0.04))
        writer.release()
        video = Path(tmp.name).read_bytes()

    with h5py.File(path, "w") as h:
        rs, ts = h.create_group("robot_state"), h.create_group("timestamps")
        for name, data in (("joint_positions", q), ("joint_velocities", qd), ("gripper_positions", np.array(grip)),
                           ("measured_force", np.array(force)), ("measured_torque", np.array(torque))):
            rs.create_dataset(name, data=data)
            ts.create_dataset(name, data=times)
        h.create_dataset("hand", data=np.void(video))
        ts.create_dataset("hand", data=cam_times)
        sg = h.create_group("segments_info")
        for i, (text, s, e, ok, low) in enumerate(segs):
            g_ = sg.create_group(str(i))
            g_.create_dataset("index", data=i)
            g_.create_dataset("start", data=t0 + s)
            g_.create_dataset("end", data=t0 + e)
            g_.create_dataset("success", data=ok)
            g_.create_dataset("text", data=text.encode())
            ll = g_.create_group("low_level")
            for j, (lt, ls, le, lok) in enumerate(low):
                lg = ll.create_group(str(j))
                lg.create_dataset("start", data=t0 + ls)
                lg.create_dataset("end", data=t0 + le)
                lg.create_dataset("success", data=lok)
                lg.create_dataset("text", data=lt.encode())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--files", type=int, default=12)
    p.add_argument("--segments", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    for i in range(args.files):
        make_file(args.out_dir / f"synthetic_{i:03d}.h5", rng, args.segments)
    print(f"wrote {args.files} files to {args.out_dir}")


if __name__ == "__main__":
    main()
