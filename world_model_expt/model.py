"""A small ensemble of action-free world models with one head per modality."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from world_model_expt.data import MODALITIES, Windows


@dataclass
class TrainConfig:
    loss: str = "balanced"          # "concat": mean over all dims; "balanced": mean over modalities
    modality_dropout: float = 0.0   # prob. of blanking a whole modality's history during training
    hidden: int = 256
    epochs: int = 60                # upper bound; training stops early on held-out episodes
    patience: int = 6
    val_frac: float = 0.15          # fraction of training episodes held out for early stopping
    weight_decay: float = 1e-4
    batch_size: int = 512
    lr: float = 1e-3
    ensemble: int = 5
    seed: int = 0
    device: str = "cpu"


class MultiHeadWorldModel(nn.Module):
    """Predicts the change in every modality from a short history of all of them."""

    def __init__(self, dims: dict[str, int], history: int, hidden: int):
        super().__init__()
        in_dim = history * sum(dims.values())
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.heads = nn.ModuleDict({m: nn.Linear(hidden, d) for m, d in dims.items()})

    def forward(self, hist: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        x = torch.cat([hist[m].flatten(1) for m in MODALITIES], dim=1)
        z = self.trunk(x)
        # residual: next = last observation + predicted change
        return {m: hist[m][:, -1] + self.heads[m](z) for m in MODALITIES}


def _loss(pred, target, kind: str) -> torch.Tensor:
    per_mod = {m: ((pred[m] - target[m]) ** 2) for m in MODALITIES}
    if kind == "concat":
        total_dims = sum(v.shape[1] for v in per_mod.values())
        return sum(v.sum(1) for v in per_mod.values()).mean() / total_dims
    if kind == "balanced":
        return sum(v.mean(1) for v in per_mod.values()).mean() / len(MODALITIES)
    raise ValueError(kind)


def _to_t(arrs: dict[str, np.ndarray], idx, device) -> dict[str, torch.Tensor]:
    return {m: torch.from_numpy(arrs[m][idx]).to(device) for m in MODALITIES}


def _mask_modalities(hist: dict[str, torch.Tensor], p: float, gen: torch.Generator) -> dict[str, torch.Tensor]:
    if p <= 0:
        return hist
    n = next(iter(hist.values())).shape[0]
    out = {}
    for m in MODALITIES:
        keep = (torch.rand(n, generator=gen) >= p).float().to(hist[m].device).view(n, 1, 1)
        out[m] = hist[m] * keep  # zero == the training mean after normalization
    return out


class Ensemble:
    def __init__(self, dims: dict[str, int], history: int, cfg: TrainConfig):
        self.cfg = cfg
        torch.manual_seed(cfg.seed)  # same seed -> same initial weights, whatever ran before
        self.members = [MultiHeadWorldModel(dims, history, cfg.hidden).to(cfg.device) for _ in range(cfg.ensemble)]

    def fit(self, data: Windows, verbose: bool = False) -> None:
        cfg = self.cfg
        episodes = np.unique(data.episode_index)
        for k, member in enumerate(self.members):
            torch.manual_seed(cfg.seed * 100 + k)
            rng = np.random.default_rng(cfg.seed * 100 + k)
            gen = torch.Generator().manual_seed(cfg.seed * 100 + k)
            # each member holds out different whole episodes for early stopping,
            # then bootstraps the remaining windows
            n_val = max(1, int(round(cfg.val_frac * len(episodes)))) if len(episodes) > 2 else 0
            val_eps = rng.choice(episodes, size=n_val, replace=False) if n_val else np.array([], dtype=int)
            is_val = np.isin(data.episode_index, val_eps)
            train_idx, val_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val)
            boot = rng.choice(train_idx, size=len(train_idx), replace=True)
            opt = torch.optim.AdamW(member.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
            best, best_state, bad = float("inf"), None, 0
            for epoch in range(cfg.epochs):
                perm = boot[rng.permutation(len(boot))]
                for s in range(0, len(perm), cfg.batch_size):
                    idx = perm[s:s + cfg.batch_size]
                    hist = _mask_modalities(_to_t(data.hist, idx, cfg.device), cfg.modality_dropout, gen)
                    loss = _loss(member(hist), _to_t(data.target, idx, cfg.device), cfg.loss)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                if not len(val_idx):
                    continue
                with torch.no_grad():
                    member.eval()
                    val = _loss(member(_to_t(data.hist, val_idx, cfg.device)),
                                _to_t(data.target, val_idx, cfg.device), cfg.loss).item()
                    member.train()
                if val < best - 1e-5:
                    best, bad = val, 0
                    best_state = {n: v.detach().clone() for n, v in member.state_dict().items()}
                else:
                    bad += 1
                    if bad >= cfg.patience:
                        break
            if best_state is not None:
                member.load_state_dict(best_state)
            if verbose:
                print(f"  member {k}: stopped after {epoch + 1} epochs, best val loss {best:.4f}", flush=True)

    @torch.no_grad()
    def predict(self, data: Windows, drop: str | None = None, batch: int = 4096) -> dict[str, np.ndarray]:
        """Ensemble predictions, shape m -> (members, N, D_m). ``drop`` blanks one input modality."""
        outs = {m: [] for m in MODALITIES}
        for member in self.members:
            member.eval()
            chunks = {m: [] for m in MODALITIES}
            for s in range(0, len(data), batch):
                idx = np.arange(s, min(s + batch, len(data)))
                hist = _to_t(data.hist, idx, self.cfg.device)
                if drop is not None:
                    hist[drop] = torch.zeros_like(hist[drop])
                pred = member(hist)
                for m in MODALITIES:
                    chunks[m].append(pred[m].cpu().numpy())
            for m in MODALITIES:
                outs[m].append(np.concatenate(chunks[m]))
            member.train()
        return {m: np.stack(v) for m, v in outs.items()}


def per_step_scores(pred: dict[str, np.ndarray], target: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per-step error of the ensemble mean and ensemble disagreement, in normalized units."""
    scores = {}
    for m in MODALITIES:
        mean = pred[m].mean(0)
        scores[f"err_{m}"] = ((mean - target[m]) ** 2).mean(1)
        scores[f"dis_{m}"] = pred[m].var(0).mean(1)
    return scores
