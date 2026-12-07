"""Loading feature files, splitting by recording, normalizing and windowing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MODALITIES = ("vision", "proprio", "ft")
LABEL_KEYS = ("high_type", "high_text", "high_success", "high_id", "low_text", "low_success")


@dataclass
class Episode:
    """One high-level action (or 'none' stretch) of one recording."""

    file: str
    episode_id: str
    t: np.ndarray
    obs: dict[str, np.ndarray]
    labels: dict[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.t)


def load_recordings(features_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    recordings = {}
    for path in sorted(Path(features_dir).glob("*.npz")):
        with np.load(path, allow_pickle=False) as z:
            recordings[path.stem] = {k: z[k] for k in z.files}
    if not recordings:
        raise FileNotFoundError(f"no .npz feature files in {features_dir}")
    return recordings


def split_recordings(names: list[str], test_frac: float, seed: int) -> tuple[list[str], list[str]]:
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(sorted(names)))
    n_test = max(1, int(round(test_frac * len(order))))
    return sorted(order[n_test:]), sorted(order[:n_test])


def episodes_from(recordings: dict, names: list[str], min_len: int) -> list[Episode]:
    """Cut each recording into contiguous runs of the same high-level action."""
    episodes = []
    for name in names:
        rec = recordings[name]
        ids = rec["high_id"]
        boundaries = np.flatnonzero(np.diff(ids)) + 1
        for run, (s, e) in enumerate(zip(np.r_[0, boundaries], np.r_[boundaries, len(ids)])):
            if e - s < min_len:
                continue
            episodes.append(Episode(
                file=name,
                episode_id=f"{name}#{run}",
                t=rec["t"][s:e],
                obs={m: rec[m][s:e].astype(np.float32) for m in MODALITIES},
                labels={k: rec[k][s:e] for k in LABEL_KEYS if k in rec},
            ))
    return episodes


class Normalizer:
    def __init__(self, episodes: list[Episode]):
        self.mean, self.std = {}, {}
        for m in MODALITIES:
            x = np.concatenate([ep.obs[m] for ep in episodes])
            std = x.std(0)
            # Near-constant dimensions (e.g. background pixels) would explode on new data,
            # so floor each std at a tenth of the modality's median std.
            floor = max(1e-6, 0.1 * float(np.median(std)))
            self.mean[m] = x.mean(0)
            self.std[m] = np.maximum(std, floor).astype(np.float32)

    def __call__(self, m: str, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean[m]) / self.std[m]).astype(np.float32)


@dataclass
class Windows:
    """Inputs (history of all modalities) and next-step targets, per modality."""

    hist: dict[str, np.ndarray]      # m -> (N, H, D_m), normalized
    target: dict[str, np.ndarray]    # m -> (N, D_m), normalized next observation
    episode_index: np.ndarray        # (N,) index into the episode list
    step_index: np.ndarray           # (N,) index of the *target* step inside the episode

    def __len__(self) -> int:
        return len(self.episode_index)

    def subset(self, mask: np.ndarray) -> "Windows":
        return Windows({m: v[mask] for m, v in self.hist.items()},
                       {m: v[mask] for m, v in self.target.items()},
                       self.episode_index[mask], self.step_index[mask])


def make_windows(episodes: list[Episode], norm: Normalizer, history: int) -> Windows:
    hist = {m: [] for m in MODALITIES}
    target = {m: [] for m in MODALITIES}
    ep_idx, step_idx = [], []
    for i, ep in enumerate(episodes):
        n = len(ep)
        if n <= history:
            continue
        normed = {m: norm(m, ep.obs[m]) for m in MODALITIES}
        starts = np.arange(n - history)
        for m in MODALITIES:
            hist[m].append(np.stack([normed[m][s:s + history] for s in starts]))
            target[m].append(normed[m][history:])
        ep_idx.append(np.full(len(starts), i))
        step_idx.append(np.arange(history, n))
    return Windows(
        {m: np.concatenate(v) for m, v in hist.items()},
        {m: np.concatenate(v) for m, v in target.items()},
        np.concatenate(ep_idx), np.concatenate(step_idx),
    )
