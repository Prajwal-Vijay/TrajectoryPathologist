"""Screen an unmodified Spatial checkpoint on disjoint starts, before selecting GRPO tasks."""
import argparse
from pathlib import Path

import numpy as np

from .experiment import freeze_config, parse_ids, read_json, write_json


ANCHOR = 4
CANDIDATES = (1, 3, 5, 6, 7, 8, 9)  # all Spatial tasks not tested in the earlier pilots
STARTS = tuple(range(32, 44))
TARGET = 30 / 48  # previous top-drawer binary success, fixed before screening


def _validate(records, task, starts):
    if len(records) != len(starts):
        raise ValueError(f"Spatial {task}: incomplete screen")
    for e, init in zip(records, starts):
        if (e["init_state_id"] != init or e["task_id"] != task or e["suite"] != "libero_spatial"
                or e["success"] not in (0, 1) or not e["init_state_sha256"]):
            raise ValueError(f"Spatial {task}: wrong screening slot, identity, or outcome")


def screen(root, task, cfg):
    from .backend import Backend
    directory = root / f"spatial_{task}"
    marker = directory / "result.json"
    if marker.is_file():
        _validate(read_json(marker)["episodes"], task, STARTS)
        return
    records = []
    with Backend({**cfg, "task_index": task}) as backend:
        for i in range(0, len(STARTS), cfg["group_size"]):
            batch = i // cfg["group_size"]
            ids = STARTS[i:i+cfg["group_size"]]
            folder = directory / f"batch{batch:03}"
            saved = folder / "episodes.json"
            seed = int(np.random.SeedSequence([cfg["seed"], 7861, batch]).generate_state(1)[0])
            if saved.exists():
                eps = read_json(saved)
            else:
                eps = backend.collect_starts(folder, list(ids), seed, cfg["horizon"])
                _validate(eps, task, ids)
                write_json(saved, eps)
            _validate(eps, task, ids)
            if any(e["group_seed"] != seed for e in eps):
                raise ValueError(f"{folder}: stale sampling seeds")
            records.extend(eps)
    wins = sum(int(e["success"]) for e in records)
    write_json(marker, dict(task_index=task, task=records[0]["instruction"], successes=wins,
                            rollouts=len(records), episodes=records))
    print(f"Spatial {task}: {wins}/{len(records)} on independent screening starts", flush=True)


def select(root):
    stats = {}
    for task in (ANCHOR, *CANDIDATES):
        r = read_json(root / f"spatial_{task}" / "result.json")
        _validate(r["episodes"], task, STARTS)
        n = len(STARTS)
        wins = sum(int(e["success"]) for e in r["episodes"])
        if (r["successes"], r["rollouts"], r["task_index"]) != (wins, n, task):
            raise ValueError(f"Spatial {task}: inconsistent screen totals")
        stats[task] = dict(successes=wins, rollouts=n, rate=wins/n, instruction=r["task"])
    # Equal-sized screens: compare integer cross-products so symmetric
    # distances from 30/48 take the documented tie break rather than roundoff.
    order = sorted(CANDIDATES, key=lambda t: (abs(48*stats[t]["successes"] - 30*len(STARTS)),
                                              stats[t]["successes"], t))
    result = dict(task_indices=[ANCHOR, *order[:2]], previous_drawer_rate=TARGET, screening_starts=STARTS,
                  selection_rule="Anchor plus two unseen tasks closest to previous drawer rate; ties: lower success, then task ID",
                  tasks=stats, total_screening_rollouts=sum(d["rollouts"] for d in stats.values()))
    write_json(root / "selection.json", result)
    print(f"Selected Spatial tasks {result['task_indices']}; {result['total_screening_rollouts']} screening rollouts.")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    cmd = p.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--tasks", type=parse_ids)
    cmd.add_argument("--select", action="store_true")
    p.add_argument("--checkpoint", type=Path)
    args = p.parse_args(argv)
    if args.select:
        select(args.root)
        return
    if not args.checkpoint or not set(args.tasks) <= {ANCHOR, *CANDIDATES}:
        p.error("provide a checkpoint and valid prespecified screening tasks")
    cfg = dict(checkpoint=str(args.checkpoint.resolve(strict=True)), seed=37, group_size=4, horizon=220,
               temperature=1.6, screening_ids=list(STARTS), previous_drawer_rate=TARGET,
               candidates=list(CANDIDATES), anchor=ANCHOR)
    freeze_config(args.root / "config.json", cfg)
    for task in args.tasks:
        screen(args.root, task, cfg)


if __name__ == "__main__":
    main()
