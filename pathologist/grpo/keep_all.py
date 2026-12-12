"""Train paired binary and ECOD-rate-rank policies on one Spatial task/seed.

``python -m pathologist.grpo.keep_all ROOT --task-index N --seed S --checkpoint PATH``

Analysis contract: ROOT/config.json freezes the protocol; ROOT/base_eval.json
and ROOT/{arm}/eval_{12,24,36}.json contain a rollout budget and 24 episodes.
Each episode identifies its task, settled start/hash, attempt within that
start (eval_slot), sampler group_seed/rng_slot, binary success and the raw
rollout directory relative to ROOT. Budget zero is shared by both arms.
ROOT/{arm}/train/group000..005/{group,update}.json are the standard training
logs. ROOT/{arm}/result.json is published only after the final evaluation.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import gc
from pathlib import Path
import random
import re
import sys

import numpy as np
import torch

from . import experiment
from .backend import Backend


ARMS = ("binary_all", "ecod_rate_rank_all")
MIXED_ECOD_ARM = experiment.RANK_ARM
DIRECT_RATE_ARM = experiment.DIRECT_RATE_ARM


def _config(checkpoint, task_index, seed):
    return dict(
        checkpoint=str(Path(checkpoint).expanduser().resolve(strict=True)),
        task_index=task_index, seed=seed, arms=list(ARMS),
        train_ids=list(range(6)), train_groups=6, eval_ids=list(range(20, 32)),
        eval_attempts_per_start=2, eval_budgets=[0, 12, 24, 36], eval_seed=37,
        group_size=6, temperature=1.6, horizon=220, lr=5e-5, epochs=2,
        # Six is both the rollout group and the replay tile: no second
        # padded forward pass, and the behavior and teacher-forcing shapes match.
        steps_per_episode=16, batch_tile=6, microbatch=6, metric_profile="reduced",
        bonus_weight=0.1, rank_step=experiment.RANK_STEP, control_rarity_measure="per_second",
    )


def _eval_schedule(cfg):
    # A sampler batch has six *different* starts. Only the second pass changes
    # the stochastic attempt for a given start. No policy, budget or training
    # seed enters this schedule.
    size, ids = cfg["group_size"], cfg["eval_ids"]
    for attempt in range(cfg["eval_attempts_per_start"]):
        for offset in range(0, len(ids), size):
            batch = (attempt * len(ids) + offset) // size
            yield batch, attempt, ids[offset:offset + size], experiment.group_seed(cfg["eval_seed"], 2, batch)


@contextmanager
def _preserve_rng():
    # Backend.sample uses a dedicated torch.Generator. Also isolate incidental
    # global RNG use so a cached/missing evaluation cannot perturb training.
    py, numpy = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[0] if torch.cuda.is_available() else []):
            yield
    finally:
        random.setstate(py)
        np.random.set_state(numpy)


def _evaluate(root, path, backend, cfg, budget, step, hashes):
    """Commit each collected batch separately; publish the analysis file last."""
    header = dict(budget=budget, policy_step=step)
    if path.exists():
        cached = experiment.read_json(path)
        if any(cached.get(k) != v for k, v in header.items()):
            raise ValueError(f"{path}: cached evaluation checkpoint mismatch")
        return cached
    episodes = []
    with _preserve_rng():
        for batch, attempt, ids, seed in _eval_schedule(cfg):
            folder = path.with_suffix("") / f"group{batch:03}"
            marker = folder / "group.json"
            cached_batch = marker.exists()
            if cached_batch:
                group = experiment.read_json(marker)
                if any(group.get(k) != v for k, v in header.items()):
                    raise ValueError(f"{marker}: cached evaluation checkpoint mismatch")
                records = group["episodes"]
            else:
                folder.mkdir(parents=True, exist_ok=True)
                records = backend.collect_starts(folder, ids, seed, cfg["horizon"])
            if len(records) != len(ids):
                raise ValueError(f"{folder}: incomplete evaluation batch")
            batch_episodes = []
            for slot, (init, rec) in enumerate(zip(ids, records)):
                expected = dict(task_id=cfg["task_index"], init_state_id=init, group_seed=seed, rng_slot=slot)
                if (any(rec.get(k) != v for k, v in expected.items()) or rec.get("success") not in (0, 1)
                        or rec.get("eval_slot", attempt) != attempt):
                    raise ValueError(f"{folder}: wrong task, start, RNG pairing or simulator outcome")
                sha = rec["init_state_sha256"]
                if (not isinstance(sha, str) or not re.fullmatch(r"[a-f0-9]{64}", sha)
                        or hashes.setdefault(init, sha) != sha):
                    raise ValueError(f"{folder}: inconsistent settled state for start {init}")
                batch_episodes.append(dict(
                    **expected, eval_slot=attempt, init_state_sha256=sha, success=rec["success"],
                    artifacts=str((folder / "rollouts" / str(slot)).relative_to(root)),
                ))
            if not cached_batch:
                experiment.write_json(marker, {**header, "episodes": batch_episodes})
            episodes.extend(batch_episodes)
    result = {**header, "episodes": episodes}
    experiment.write_json(path, result)
    return result


def _run_arm(root, cfg, arm, command):
    dest = root / arm
    base_root = Path(cfg.get("base_reference", root))
    base_path = base_root / "base_eval.json"
    budgets = cfg["eval_budgets"][1:]
    if (dest / "result.json").exists():
        if not all(p.is_file() for p in (base_path, *(dest / f"eval_{b}.json" for b in budgets))):
            raise ValueError(f"{dest}: completed run is missing a required evaluation")
        return
    # This function releases its backend before the next arm loads its own
    # fresh seeded base + LoRA. Never restore an arm checkpoint for budget 0.
    with Backend(cfg) as backend:
        info = {**experiment.provenance(cfg["checkpoint"], command=command), "simulator": backend.workers.provenance}
        paths = [dest / "provenance.json"]
        if base_root == root:
            paths.append(root / "base_eval" / "provenance.json")
        for path in paths:
            if not path.exists():
                experiment.write_json(path, info)
        if base_root != root and not base_path.is_file():
            raise ValueError(f"{base_path}: missing frozen reference evaluation")
        base = _evaluate(base_root, base_path, backend, cfg, 0, 0, {})
        hashes = {e["init_state_id"]: e["init_state_sha256"] for e in base["episodes"]}
        train = [(init, experiment.group_seed(cfg["seed"], 1, i)) for i, init in enumerate(cfg["train_ids"])]
        for count, step in experiment.train_groups(root, backend, arm, cfg, train, scale=1.0):
            budget = count * cfg["group_size"]
            # train_groups first yields the *restored* checkpoint, including
            # when a process stopped after committing an update but before eval.
            if budget in budgets:
                last = _evaluate(root, dest / f"eval_{budget}.json", backend, cfg, budget, step, hashes)
        if budget != budgets[-1] or not all((dest / f"eval_{b}.json").is_file() for b in budgets):
            raise RuntimeError(f"{dest}: incomplete budget curve")
        experiment.write_json(dest / "result.json", dict(
            train_rollouts=budget, optimizer_steps=step, held_out_episodes=len(last["episodes"]),
            held_out_successes=sum(int(e["success"]) for e in last["episodes"]),
        ))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Artifact directory for one task/seed")
    parser.add_argument("--task-index", type=int, choices=range(10), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local HF OpenVLA LIBERO-Spatial checkpoint")
    parser.add_argument("--arm", choices=(*ARMS, MIXED_ECOD_ARM, DIRECT_RATE_ARM),
                        help="Run one arm. ecod_rate_only_all uses exactly negative pooled ECOD per second.")
    parser.add_argument("--base-reference", type=Path,
                        help="For the direct-rate arm, reuse the untrained evaluation from a matched keep-all run.")
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**64:
        parser.error("--seed must be an unsigned 64-bit integer")
    cfg = _config(args.checkpoint, args.task_index, args.seed)
    if args.base_reference is not None:
        ref = args.base_reference.resolve(strict=True)
        if (args.arm != DIRECT_RATE_ARM or experiment.read_json(ref / "config.json") != cfg
                or not (ref / "base_eval.json").is_file() or ref == args.root.resolve()):
            parser.error("--base-reference requires a completed, separate keep-all base with identical settings")
        cfg["base_reference"] = str(ref)
    if args.arm in (MIXED_ECOD_ARM, DIRECT_RATE_ARM):
        cfg["arms"] = [args.arm]
    command = [sys.executable, "-m", "pathologist.grpo.keep_all", *(sys.argv[1:] if argv is None else argv)]
    args.root.mkdir(parents=True, exist_ok=True)
    # Per-root lock: even two independently scheduled --arm processes cannot
    # race on the shared base/config or on a half-written batch/checkpoint.
    with (args.root / ".keep_all.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        experiment.freeze_config(args.root / "config.json", cfg)
        for arm in (args.arm,) if args.arm else ARMS:
            _run_arm(args.root, cfg, arm, command)
            gc.collect()  # Release cyclic model references before loading the next 7B policy.


if __name__ == "__main__":
    main()
