"""Compare ECOD/s-only training to its matched, already collected controls."""
import argparse
from collections import Counter
from fractions import Fraction
import json
import os
from pathlib import Path

import numpy as np

from . import efficiency as e


ARMS = (*e.ARMS, e.DIRECT)


def _cost(curves, target):
    first = {arm: min((b for b, value in points.items() if value >= target), default=None)
             for arm, points in curves.items()}
    b, d = first[e.BINARY], first[e.DIRECT]
    return dict(target_success=float(target), first_measured_budget=first,
                rollouts_saved_vs_binary=b - d if b is not None and d is not None else None)


def _overview(runs):
    tallies = {a: {b: dict(successes=sum(r["curves"][a][b]["successes"] for r in runs),
                           episodes=sum(r["curves"][a][b]["episodes"] for r in runs)) for b in e.BUDGETS}
               for a in ARMS}
    curves = {a: {b: Fraction(p["successes"], p["episodes"]) for b, p in pts.items()}
              for a, pts in tallies.items()}
    return dict(
        curves=tallies,
        final_direct_minus_binary=float(curves[e.DIRECT][36] - curves[e.BINARY][36]),
        cost_to_base_plus_10pp=_cost(curves, curves[e.BINARY][0] + Fraction(1, 10)),
        cost_to_binary_peak=_cost(curves, max(curves[e.BINARY].values())),
        train_rollouts={a: sum(r["training"][a]["train_rollouts"] for r in runs) for a in ARMS},
        discarded_train_rollouts={a: sum(r["training"][a]["discarded_train_rollouts"] for r in runs) for a in ARMS},
        homogeneous_groups_updated={a: sum(r["training"][a]["homogeneous_groups_updated"] for r in runs) for a in ARMS},
    )


def compare(task_root):
    cfg = e._read(task_root / "config.json")
    ref = Path(cfg["base_reference"])
    expected = {**e._read(ref / "config.json"), "arms": [e.DIRECT], "base_reference": str(ref)}
    e._check(cfg == expected, task_root, "direct arm and historical control configurations differ")
    hashes = {}
    old = e._run(ref, hashes)
    keys, base = e._eval(ref / "base_eval.json", 0, 0, cfg, hashes, set(), None)
    direct = task_root / e.DIRECT
    training, steps = e._train(direct, cfg, e.DIRECT, hashes, {})
    result = e._read(direct / "result.json")
    e._check(result["train_rollouts"] == 36 and result["optimizer_steps"] == steps[36],
             direct, "inconsistent final training counts")
    evaluations, artifacts = {}, set()
    for b in e.BUDGETS:
        matrix = base if b == 0 else e._eval(direct / f"eval_{b}.json", b, steps[b], cfg, hashes, artifacts, keys)[1]
        evaluations[b] = dict(successes=int(matrix.sum()), episodes=int(matrix.size), optimizer_steps=steps[b])
    e._check(result["held_out_successes"] == evaluations[36]["successes"] and
             result["held_out_episodes"] == evaluations[36]["episodes"], direct, "inconsistent final evaluation counts")
    curves = {a: {p["budget"]: {k: p[k] for k in ("successes", "episodes", "optimizer_steps")}
                  for p in old["arms"][a]["learning_curve"]} for a in e.ARMS}
    curves[e.DIRECT] = evaluations
    mixed = Counter()
    opposed = Counter()
    for g in sorted((direct / "train").glob("group*/group.json")):
        rows = e._read(g)["episodes"]
        if 0 < sum(int(r["success"]) for r in rows) < len(rows):
            rewards = [r["reward"] for r in rows]
            mean = np.mean(rewards)
            for row in rows:
                status = "success" if row["success"] else "failure"
                sign = "positive" if row["reward"] > mean else "negative" if row["reward"] < mean else "zero"
                opposed[f"{status}_{sign}_advantage"] += 1
        for win in (r["reward"] for r in rows if r["success"]):
            for fail in (r["reward"] for r in rows if not r["success"]):
                mixed["success_higher" if win > fail else "failure_higher" if fail > win else "tie"] += 1
    return dict(task=cfg["task_index"], seed=cfg["seed"], curves=curves,
                training={a: old["arms"][a]["training"] for a in e.ARMS} | {e.DIRECT: training},
                mixed_rollout_reward_order=dict(mixed), mixed_advantage_signs=dict(opposed))


def _interim(folder, dest):
    budgets = [b for b in e.BUDGETS[1:] if (dest / f"eval_{b}.json").is_file()]
    if not budgets:
        return {}
    cfg = e._read(folder / "config.json")
    ref = Path(cfg["base_reference"])
    hashes, artifacts = {}, set()
    keys, _ = e._eval(ref / "base_eval.json", 0, 0, cfg, hashes, set(), None)
    points = {}
    for b in budgets:
        boundary = dest / "train" / f"group{b // e.GROUP_SIZE - 1:03}" / "update.json"
        step = e._read(boundary)["policy_step"]
        matrix = e._eval(dest / f"eval_{b}.json", b, step, cfg, hashes, artifacts, keys)[1]
        counts = {e.DIRECT: int(matrix.sum())}
        for arm in e.ARMS:
            path = ref / arm / f"eval_{b}.json"
            step = e._read(ref / arm / "train" / boundary.parent.name / "update.json")["policy_step"]
            comparison = e._eval(path, b, step, cfg, hashes, artifacts, keys)[1]
            counts[arm] = int(comparison.sum())
        points[b] = dict(successes_by_arm=counts, episodes_per_arm=int(matrix.size))
    return points


def analyze(root):
    protocol = e._read(root / "protocol.json")
    runs, pending = [], []
    for task in protocol["task_indices"]:
        for seed in protocol["training_seeds"]:
            folder = root / f"spatial_{task}/seed_{seed}"
            dest = folder / e.DIRECT
            if not (dest / "result.json").is_file():
                pending.append(dict(task=task, seed=seed, groups_logged=len(list(dest.glob("train/group*/update.json"))),
                                    held_out_checkpoints=_interim(folder, dest)))
                continue
            run = compare(folder)
            runs.append({**run, "comparison": _overview([run])})
    report = dict(arms=list(ARMS), usable_runs=len(runs), finished=not pending, pending=pending, runs=runs,
                  by_task={t: _overview([r for r in runs if r["task"] == t])
                           for t in sorted({r["task"] for r in runs})},
                  overall_completed_runs=_overview(runs) if runs else None,
                  definitions="Rollout costs use all generated training episodes, including skipped updates. "
                              "A missing target budget means unreached; zero means already reached before training. "
                              "Summaries exclude unfinished task/seed pairs. Historical controls were not rerun.")
    path = root / "summary.json"
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    report = analyze(args.root)
    print(f"{report['usable_runs']} completed task/seed pairs; {len(report['pending'])} pending")


if __name__ == "__main__":
    main()
