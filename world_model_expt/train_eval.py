"""Train world-model ensembles under different loss settings and score every test step.

Writes, for each configuration, ``steps.csv`` (one row per predicted test step,
with per-modality error and ensemble disagreement plus REASSEMBLE labels) and
``input_ablation.csv`` (error of every head when one input modality is blanked).

Example::

    python -m world_model_expt.train_eval --features-dir wm_features --out-dir wm_runs
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from world_model_expt.data import MODALITIES, episodes_from, load_recordings, make_windows, Normalizer, split_recordings
from world_model_expt.model import Ensemble, TrainConfig, per_step_scores

CONFIGS = {
    # loss weighted by dimension count: vision (hundreds of dims) dominates
    "concat": dict(loss="concat", modality_dropout=0.0),
    # each modality's loss weighted equally
    "balanced": dict(loss="balanced", modality_dropout=0.0),
    # equal weighting + randomly blanking whole modalities during training
    "balanced_dropout": dict(loss="balanced", modality_dropout=0.3),
}


def steps_frame(episodes, windows, scores) -> pd.DataFrame:
    rows = {
        "file": [episodes[i].file for i in windows.episode_index],
        "episode_id": [episodes[i].episode_id for i in windows.episode_index],
        "t": [float(episodes[i].t[s]) for i, s in zip(windows.episode_index, windows.step_index)],
    }
    for key in ("high_type", "high_text", "high_success", "low_text", "low_success"):
        rows[key] = [episodes[i].labels[key][s] for i, s in zip(windows.episode_index, windows.step_index)]
    rows.update({k: v for k, v in scores.items()})
    return pd.DataFrame(rows)


def run(args) -> None:
    recordings = load_recordings(args.features_dir)
    train_names, test_names = split_recordings(list(recordings), args.test_frac, args.seed)
    train_eps = episodes_from(recordings, train_names, args.history + 2)
    test_eps = episodes_from(recordings, test_names, args.history + 2)
    norm = Normalizer(train_eps)
    train_w = make_windows(train_eps, norm, args.history)
    test_w = make_windows(test_eps, norm, args.history)
    dims = {m: train_w.target[m].shape[1] for m in MODALITIES}
    print(f"recordings: {len(train_names)} train / {len(test_names)} test; "
          f"windows: {len(train_w)} train / {len(test_w)} test; dims: {dims}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"train_files": train_names, "test_files": test_names, "dims": dims,
               "history": args.history, "configs": {}}
    for name in args.configs:
        cfg = TrainConfig(**CONFIGS[name], epochs=args.epochs, ensemble=args.ensemble,
                          hidden=args.hidden, seed=args.seed, device=args.device)
        print(f"== {name}: {asdict(cfg)}", flush=True)
        start = time.time()
        ens = Ensemble(dims, args.history, cfg)
        ens.fit(train_w, verbose=args.verbose)
        scores = per_step_scores(ens.predict(test_w), test_w.target)
        # reference: "nothing changes" baseline that copies the last observation
        for m in MODALITIES:
            scores[f"naive_{m}"] = ((test_w.hist[m][:, -1] - test_w.target[m]) ** 2).mean(1)
        frame = steps_frame(test_eps, test_w, scores)
        out = args.out_dir / name
        out.mkdir(exist_ok=True)
        frame.to_csv(out / "steps.csv", index=False)

        ablation = []
        for drop in [None, *MODALITIES]:
            s = per_step_scores(ens.predict(test_w, drop=drop), test_w.target)
            for m in MODALITIES:
                ablation.append({"dropped_input": drop or "none", "predicted": m, "err": float(s[f"err_{m}"].mean())})
        pd.DataFrame(ablation).to_csv(out / "input_ablation.csv", index=False)

        summary["configs"][name] = {
            "train_config": asdict(cfg),
            "seconds": round(time.time() - start, 1),
            "test_err": {m: float(scores[f"err_{m}"].mean()) for m in MODALITIES},
            "test_dis": {m: float(scores[f"dis_{m}"].mean()) for m in MODALITIES},
            "copy_last_baseline_err": {m: float(scores[f"naive_{m}"].mean()) for m in MODALITIES},
        }
        print(f"   test err {summary['configs'][name]['test_err']}", flush=True)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    p.add_argument("--history", type=int, default=3)
    p.add_argument("--epochs", type=int, default=60, help="max epochs (early stopping)")
    p.add_argument("--ensemble", type=int, default=5)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--verbose", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
