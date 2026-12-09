"""SimpleVLA-RL-style group standardization and clipped action-token updates."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch


@dataclass
class Replay:
    # Aligned *pre-action* policy inputs, sampled action tokens, and sampling log p.
    frames: Sequence[np.ndarray]
    tokens: np.ndarray
    old_logps: np.ndarray


def group_advantages(rewards, outcomes, *, mixed_only: bool):
    """Filter by real environment outcomes, never by variance of shaped rewards."""
    r = np.asarray(rewards, dtype=np.float64)
    y = np.asarray(outcomes)
    if r.ndim != 1 or len(r) < 2 or y.shape != r.shape:
        raise ValueError("one reward and outcome per rollout, group size >= 2 required")
    if not np.all(np.isfinite(r)) or not np.isin(y, [0, 1]).all():
        raise ValueError("nonfinite reward or nonbinary outcome")
    if mixed_only and np.all(y == y[0]):
        return None, "homogeneous_outcome"
    if r.max() == r.min():
        return None, "constant_reward"
    return ((r - r.mean()) / (r.std() + 1e-8)).astype(np.float32), None


def update_group(
    replays: Sequence[Replay], advantages, log_prob: Callable, optimizer,
    *, rng: np.random.Generator, steps_per_episode: int = 16, batch_size: int = 4,
    clip_low: float = 0.2, clip_high: float = 0.28, epochs: int = 1,
):
    """Optimize an equal-trajectory-weight estimator of the clipped token objective.

    Sample an equal number of time steps uniformly within each episode, then use
    all action tokens at those steps. The behavior log probabilities are fixed
    from collection, including its action mask and temperature. No KL penalty,
    matching SimpleVLA-RL §3.4. One optimizer step per epoch, with microbatches.
    """
    if min(steps_per_episode, batch_size, epochs) < 1:
        raise ValueError("training sizes must be positive")
    if not (0 < clip_low < 1 and clip_high > 0):
        raise ValueError("invalid ratio clipping bounds")
    adv = np.asarray(advantages, dtype=np.float32)
    if adv.shape != (len(replays),) or not np.isfinite(adv).all():
        raise ValueError("invalid episode advantages")
    for r in replays:
        if not (len(r.frames) == len(r.tokens) == len(r.old_logps) > 0):
            raise ValueError("misaligned policy replay")
        if r.tokens.ndim != 2 or r.tokens.shape != r.old_logps.shape:
            raise ValueError("per-token sampling log probabilities required")
        if not np.isfinite(r.old_logps).all():
            raise ValueError("nonfinite sampling log probabilities")
    params = [p for g in optimizer.param_groups for p in g["params"] if p.requires_grad]
    history = []
    for _ in range(epochs):
        pairs = [(i, int(t)) for i, r in enumerate(replays) for t in
                 rng.choice(len(r.frames), steps_per_episode, replace=len(r.frames) < steps_per_episode)]
        rng.shuffle(pairs)
        optimizer.zero_grad(set_to_none=True)
        loss_sum = abs_log_ratio = clip_fraction = 0.0
        for start in range(0, len(pairs), batch_size):
            part = pairs[start:start + batch_size]
            frames = [replays[i].frames[t] for i, t in part]
            tokens = np.stack([replays[i].tokens[t] for i, t in part])
            logp = log_prob(frames, tokens).float()
            old = torch.as_tensor(np.stack([replays[i].old_logps[t] for i, t in part]), device=logp.device)
            if logp.shape != old.shape:
                raise ValueError("training and rollout log probabilities must both be [batch, token]")
            a = torch.as_tensor([float(adv[i]) for i, _ in part], device=logp.device)[:, None]
            delta = logp - old
            ratio = delta.exp()
            objective = torch.minimum(ratio * a, ratio.clamp(1 - clip_low, 1 + clip_high) * a)
            loss = -objective.mean() * (len(part) / len(pairs))
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite GRPO loss")
            loss.backward()
            loss_sum += float(loss.detach())
            abs_log_ratio += float(delta.detach().abs().mean()) * len(part) / len(pairs)
            clip_fraction += float(((ratio < 1-clip_low) | (ratio > 1+clip_high)).float().mean()) * len(part) / len(pairs)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(loss=loss_sum, grad_norm=float(norm), sampled_actions=len(pairs),
                            abs_log_ratio=abs_log_ratio, clip_fraction=clip_fraction))
    return history
