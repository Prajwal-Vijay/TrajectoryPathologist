"""Offline active learning: does the model's own disagreement pick better data?

Training data are grown one batch of high-level episodes at a time, chosen
either at random or by the current ensemble's disagreement. After each round
the test error is measured overall and on contact-rich actions
(insert/remove), per modality. Episodes are whole REASSEMBLE high-level
actions; test recordings are never in the pool.

Example::

    python -m world_model_expt.active_learning --features-dir wm_features --out-dir wm_al
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from world_model_expt.data import MODALITIES, episodes_from, load_recordings, make_windows, Normalizer, split_recordings
from world_model_expt.model import Ensemble, TrainConfig, per_step_scores

CONTACT_TYPES = ("insert", "remove")


def episode_disagreement(ens: Ensemble, pool_eps, norm, history, ref: dict[str, float]) -> np.ndarray:
    """Mean disagreement per pool episode, each modality scaled by its typical level."""
    w = make_windows(pool_eps, norm, history)
    s = per_step_scores(ens.predict(w), w.target)
    per_step = sum(s[f"dis_{m}"] / ref[m] for m in MODALITIES) / len(MODALITIES)
    out = np.zeros(len(pool_eps))
    counts = np.bincount(w.episode_index, minlength=len(pool_eps))
    np.add.at(out, w.episode_index, per_step)
    return out / np.maximum(counts, 1)


def evaluate(ens: Ensemble, test_eps, test_w) -> dict[str, float]:
    s = per_step_scores(ens.predict(test_w), test_w.target)
    types = np.array([test_eps[i].labels["high_type"][j] for i, j in zip(test_w.episode_index, test_w.step_index)])
    contact = np.isin(types, CONTACT_TYPES)
    out = {}
    for m in MODALITIES:
        out[f"err_{m}_all"] = float(s[f"err_{m}"].mean())
        out[f"err_{m}_contact"] = float(s[f"err_{m}"][contact].mean()) if contact.any() else float("nan")
    return out


def run(args) -> None:
    recordings = load_recordings(args.features_dir)
    train_names, test_names = split_recordings(list(recordings), args.test_frac, args.seed)
    pool_all = episodes_from(recordings, train_names, args.history + 2)
    test_eps = episodes_from(recordings, test_names, args.history + 2)
    dims = {m: pool_all[0].obs[m].shape[1] for m in MODALITIES}
    print(f"pool episodes {len(pool_all)}, test episodes {len(test_eps)}", flush=True)

    rows = []
    for rep in range(args.repeats):
        rng = np.random.default_rng(1000 + rep)
        init = list(rng.choice(len(pool_all), size=min(args.init, len(pool_all)), replace=False))
        # per-dimension mean/std from the whole pool. Both strategies share it, so the
        # comparison stays fair; stats from a few initial episodes are too unstable for vision.
        norm = Normalizer(pool_all)
        test_w = make_windows(test_eps, norm, args.history)
        for strategy in args.strategies:
            chosen = list(init)
            srng = np.random.default_rng(2000 + rep)
            for rnd in range(args.rounds + 1):
                cfg = TrainConfig(loss="balanced", epochs=args.epochs, ensemble=args.ensemble,
                                  hidden=args.hidden, seed=rep * 10 + rnd, device=args.device)
                ens = Ensemble(dims, args.history, cfg)
                train_w = make_windows([pool_all[i] for i in chosen], norm, args.history)
                ens.fit(train_w)
                metrics = evaluate(ens, test_eps, test_w)
                rows.append({"repeat": rep, "strategy": strategy, "round": rnd,
                             "n_episodes": len(chosen), "n_windows": len(train_w), **metrics})
                print(f"rep {rep} {strategy:>12} round {rnd}: {len(chosen)} eps, "
                      f"ft contact err {metrics['err_ft_contact']:.4f}", flush=True)
                if rnd == args.rounds:
                    break
                remaining = [i for i in range(len(pool_all)) if i not in set(chosen)]
                if not remaining:
                    break
                k = min(args.batch, len(remaining))
                if strategy == "random":
                    picked = list(srng.choice(remaining, size=k, replace=False))
                else:
                    tr = per_step_scores(ens.predict(train_w), train_w.target)
                    ref = {m: float(tr[f"dis_{m}"].mean()) + 1e-8 for m in MODALITIES}
                    score = episode_disagreement(ens, [pool_all[i] for i in remaining], norm, args.history, ref)
                    picked = [remaining[i] for i in np.argsort(-score)[:k]]
                chosen.extend(picked)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out_dir / "active_learning.csv", index=False)
    (args.out_dir / "active_learning_config.json").write_text(json.dumps(vars(args), indent=2, default=str))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--strategies", nargs="+", default=["random", "disagreement"])
    p.add_argument("--init", type=int, default=40, help="initial number of episodes")
    p.add_argument("--batch", type=int, default=40, help="episodes added per round")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--history", type=int, default=3)
    p.add_argument("--epochs", type=int, default=40, help="max epochs (early stopping)")
    p.add_argument("--ensemble", type=int, default=3)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    run(p.parse_args())


if __name__ == "__main__":
    main()
