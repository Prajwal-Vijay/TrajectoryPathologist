"""Turn REASSEMBLE .h5 recordings into synchronized per-modality feature files.

For every recording this writes one ``<stem>.npz`` with arrays sampled on a
uniform time grid:

* ``vision``  - per-frame embedding of one camera (DINOv2 CLS or tiny pixels)
* ``proprio`` - joint positions, joint velocities, gripper positions
* ``ft``      - wrist force and torque
* labels      - high-level action type/text/success and low-level text/success

REASSEMBLE stores observations but no action commands, so the world model
trained on these files is action-free: it predicts the next observation from a
short history of observations.

Example::

    python -m world_model_expt.extract_features \
        --data-root /path/to/REASSEMBLE --out-dir wm_features \
        --camera hand --encoder dinov2 --hz 10
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from pathologist.adapters.reassemble_bundle import _global_timestamp_origin, _parse_segments

PROPRIO_KEYS = ("joint_positions", "joint_velocities", "gripper_positions")
FT_KEY_OPTIONS = (
    ("measured_force", "measured_torque"),
    ("compensated_base_force", "compensated_base_torque"),
    ("compensated_base_force",),
)
ACTION_TYPES = ("pick", "place", "insert", "remove")


def _series(handle, name: str, origin: float):
    path, tpath = f"robot_state/{name}", f"timestamps/{name}"
    if path not in handle or tpath not in handle:
        return None
    values = np.asarray(handle[path][:], dtype=np.float64)
    times = np.asarray(handle[tpath][:], dtype=np.float64) - origin
    count = min(len(values), len(times))
    if count == 0:
        return None
    values = values[:count].reshape(count, -1)
    times = times[:count]
    order = np.argsort(times, kind="stable")
    return times[order], values[order]


def _interp(times: np.ndarray, values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(grid, times, values[:, j]) for j in range(values.shape[1])], axis=1)


def _stack_keys(handle, keys, origin, grid):
    parts = []
    for key in keys:
        series = _series(handle, key, origin)
        if series is None:
            return None
        parts.append(_interp(*series, grid))
    return np.concatenate(parts, axis=1)


class _Encoder:
    def __init__(self, kind: str, device: str = "cpu", pixel_size: int = 16):
        self.kind = kind
        self.pixel_size = pixel_size
        self.device = device
        if kind == "dinov2":
            import torch

            self.torch = torch
            self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device).eval()
            self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
            self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        elif kind != "pixels":
            raise ValueError(f"unknown encoder {kind}")

    def __call__(self, frames_bgr: list[np.ndarray]) -> np.ndarray:
        import cv2

        if self.kind == "pixels":
            out = [
                cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (self.pixel_size, self.pixel_size),
                           interpolation=cv2.INTER_AREA).astype(np.float32).ravel() / 255.0
                for f in frames_bgr
            ]
            return np.stack(out)
        torch = self.torch
        feats = []
        for start in range(0, len(frames_bgr), 64):
            batch = np.stack([
                cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA)
                for f in frames_bgr[start:start + 64]
            ]).astype(np.float32) / 255.0
            x = torch.from_numpy(batch).permute(0, 3, 1, 2).to(self.device)
            x = (x - self.mean) / self.std
            with torch.no_grad():
                feats.append(self.model(x).cpu().numpy())
        return np.concatenate(feats).astype(np.float32)


def _vision(handle, camera: str, origin: float, grid: np.ndarray, encoder: _Encoder) -> np.ndarray | None:
    import cv2

    if camera not in handle or f"timestamps/{camera}" not in handle:
        return None
    frame_times = np.asarray(handle[f"timestamps/{camera}"][:], dtype=np.float64) - origin
    # index of the latest frame at or before each grid time (no peeking ahead)
    wanted = np.clip(np.searchsorted(frame_times, grid, side="right") - 1, 0, len(frame_times) - 1)
    needed = set(int(i) for i in wanted)
    with tempfile.NamedTemporaryFile(suffix=".mp4") as tmp:
        tmp.write(bytes(handle[camera][()]))
        tmp.flush()
        capture = cv2.VideoCapture(tmp.name)
        decoded: dict[int, np.ndarray] = {}
        index, last = 0, None
        while index <= max(needed):
            ok, frame = capture.read()
            if not ok:
                break
            last = frame
            if index in needed:
                decoded[index] = frame
            index += 1
        capture.release()
    if not decoded:
        return None
    unique = sorted(decoded)
    feats = dict(zip(unique, encoder([decoded[i] for i in unique])))
    fallback = feats[unique[-1]]
    return np.stack([feats.get(int(i), fallback) for i in wanted]).astype(np.float32)


def _labels(segments, grid: np.ndarray) -> dict[str, np.ndarray]:
    n = len(grid)
    out = {
        "high_type": np.full(n, "none", dtype=object),
        "high_text": np.full(n, "", dtype=object),
        "high_success": np.full(n, -1, dtype=np.int8),
        "high_id": np.full(n, -1, dtype=np.int32),
        "low_text": np.full(n, "", dtype=object),
        "low_success": np.full(n, -1, dtype=np.int8),
    }
    high_index = 0
    for seg in segments:
        mask = (grid >= seg.start_sec) & (grid < seg.end_sec)
        if seg.level == "high":
            first = seg.text.strip().split(" ")[0].lower() if seg.text.strip() else "none"
            out["high_type"][mask] = first if first in ACTION_TYPES else "none"
            out["high_text"][mask] = seg.text
            out["high_success"][mask] = int(seg.success)
            out["high_id"][mask] = high_index
            high_index += 1
        else:
            out["low_text"][mask] = seg.text
            out["low_success"][mask] = int(seg.success)
    return {k: v.astype(str) if v.dtype == object else v for k, v in out.items()}


def extract_file(h5_path: Path, out_dir: Path, camera: str, encoder: _Encoder, hz: float) -> dict:
    import h5py

    with h5py.File(h5_path, "r") as handle:
        origin = _global_timestamp_origin(handle)
        first = _series(handle, PROPRIO_KEYS[0], origin)
        if first is None:
            return {"file": h5_path.name, "status": "skipped: no joint_positions"}
        grid = np.arange(max(0.0, first[0][0]), first[0][-1], 1.0 / hz)
        proprio = _stack_keys(handle, PROPRIO_KEYS, origin, grid)
        ft, ft_keys = None, None
        for keys in FT_KEY_OPTIONS:
            ft = _stack_keys(handle, keys, origin, grid)
            if ft is not None:
                ft_keys = keys
                break
        vision = _vision(handle, camera, origin, grid, encoder)
        if proprio is None or ft is None or vision is None:
            missing = [n for n, a in (("proprio", proprio), ("ft", ft), ("vision", vision)) if a is None]
            return {"file": h5_path.name, "status": f"skipped: missing {missing}"}
        labels = _labels(_parse_segments(handle, origin), grid)
    np.savez_compressed(
        out_dir / f"{h5_path.stem}.npz",
        t=grid.astype(np.float32),
        vision=vision.astype(np.float32),
        proprio=proprio.astype(np.float32),
        ft=ft.astype(np.float32),
        **labels,
    )
    return {"file": h5_path.name, "status": "ok", "steps": int(len(grid)), "ft_keys": list(ft_keys),
            "dims": {"vision": int(vision.shape[1]), "proprio": int(proprio.shape[1]), "ft": int(ft.shape[1])}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--camera", default="hand", help="hand, hama1 or hama2")
    parser.add_argument("--encoder", default="dinov2", choices=["dinov2", "pixels"])
    parser.add_argument("--pixel-size", type=int, default=16)
    parser.add_argument("--hz", type=float, default=10.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(args.data_root.rglob("*.h5")) if args.data_root.is_dir() else [args.data_root]
    files = files[: args.max_files] if args.max_files else files
    encoder = _Encoder(args.encoder, args.device, args.pixel_size)
    log = []
    for i, path in enumerate(files, 1):
        if (args.out_dir / f"{path.stem}.npz").exists() and not args.overwrite:
            log.append({"file": path.name, "status": "exists"})
            continue
        try:
            entry = extract_file(path, args.out_dir, args.camera, encoder, args.hz)
        except Exception as exc:  # keep going on a bad recording
            entry = {"file": path.name, "status": f"error: {exc!r}"}
        log.append(entry)
        print(f"[{i}/{len(files)}] {entry['file']}: {entry['status']}", flush=True)
    meta = {"camera": args.camera, "encoder": args.encoder, "hz": args.hz, "files": log}
    (args.out_dir / "extraction_log.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
