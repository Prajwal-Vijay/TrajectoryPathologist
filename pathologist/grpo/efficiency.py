"""Compare keep-all policies at matched rollout budgets, using completed manifests only.

python -m pathologist.grpo.efficiency TASK_SEED_ROOT [TASK_SEED_ROOT ...] --output OUTDIR
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np


BINARY, RANK = ARMS = ("binary_all", "ecod_rate_rank_all")
DIRECT = "ecod_rate_only_all"
BUDGETS = (0, 12, 24, 36)
GROUP_SIZE = 6
SLOTS = (0, 1)
BOOTSTRAP_SEED = 1287
N_RESAMPLES = 10_000


def _check(ok, where, message):
    if not ok:
        raise ValueError(f"{where}: {message}")


def _read(path):
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    _check(isinstance(data, dict), path, "expected a JSON object")
    return data


def _int(record, key, path):
    n = record.get(key)
    _check(type(n) is int and n >= 0, path, f"invalid {key}: {n!r}")
    return n


def _number(record, key, path):
    x = record.get(key)
    _check(type(x) in (float, int) and math.isfinite(x), path, f"invalid {key}: {x!r}")
    return x


def _ids(cfg, key, path):
    ids = cfg.get(key)
    _check(isinstance(ids, list) and ids and all(type(i) is int and i >= 0 for i in ids)
           and len(ids) == len(set(ids)), path, f"invalid {key}")
    return ids


def _episodes(data, n, path):
    eps = data.get("episodes")
    _check(isinstance(eps, list) and len(eps) == n and all(isinstance(e, dict) for e in eps),
           path, f"expected {n} episode records")
    return eps


def _identity(ep, task, hashes, path):
    init = _int(ep, "init_state_id", path)
    seed = _int(ep, "group_seed", path)
    slot = _int(ep, "rng_slot", path)
    _check(slot < GROUP_SIZE, path, "rng_slot outside the rollout group")
    _check(_int(ep, "task_id", path) == task and ep.get("suite", "libero_spatial") == "libero_spatial",
           path, "task_id or suite does not match config")
    digest = ep.get("init_state_sha256")
    _check(isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{64}", digest), path, "invalid init_state_sha256")
    _check(hashes.setdefault((task, init), digest) == digest, path, f"state hash mismatch for start {init}")
    y = ep.get("success")
    _check(type(y) in (int, bool) and y in (0, 1), path, "expected binary simulator success")
    if "termination" in ep:
        _check(ep["termination"] in (("success",) if y else ("horizon", "simulator_done")),
               path, "termination disagrees with success")
    return init, seed, slot


def _group_seed(seed, phase, i):
    # experiment.group_seed, without importing the training stack into a CPU report.
    return int(np.random.SeedSequence([seed, phase, i]).generate_state(1)[0])


def _eval(path, budget, step, cfg, hashes, artifacts, reference):
    data = _read(path)
    _check(_int(data, "budget", path) == budget, path, "wrong eval budget")
    if "policy_step" in data:
        _check(_int(data, "policy_step", path) == step, path, "evaluation policy_step inconsistent with training")
    expected = {(i, slot) for i in cfg["eval_ids"] for slot in SLOTS}
    keys, outcomes = {}, {}
    for ep in _episodes(data, len(expected), path):
        init, seed, rng = _identity(ep, cfg["task_index"], hashes, path)
        key = init, _int(ep, "eval_slot", path)
        _check(key in expected and key not in keys, path, f"unexpected or duplicate held-out start/slot {key}")
        keys[key] = seed, rng
        outcomes[key] = int(ep["success"])
        if "artifacts" in ep:
            rel = ep["artifacts"]
            _check(isinstance(rel, str) and rel and not Path(rel).is_absolute() and ".." not in Path(rel).parts,
                   path, "invalid episode artifacts path")
            _check(Path(rel) not in artifacts, path, "reused episode artifacts")
            artifacts.add(Path(rel))
    _check(reference is None or keys == reference, path, "held-out group_seed/rng_slot keys differ from schedule")
    _check(len(set(keys.values())) == len(expected), path, "reused held-out group_seed/rng_slot")
    matrix = np.array([[outcomes[i, s] for s in SLOTS] for i in cfg["eval_ids"]], dtype=int)
    return keys, matrix


def _validate_rewards(arm, eps, path):
    ys = [int(e["success"]) for e in eps]
    rewards = [_number(e, "reward", path) for e in eps]
    if arm == BINARY:
        _check(rewards == ys, path, "binary arm rewards must equal simulator outcomes")
    elif arm == DIRECT:
        for e, reward in zip(eps, rewards):
            rate = _number(e, "rarity_per_second", path)
            area = _number(e, "area", path)
            span = _number(e, "scored_duration_s", path)
            _check(rate >= 0 and span > 0 and rate == area / span and reward == -rate
                   and "rank_in_outcome" not in e, path, "direct reward must equal negative ECOD/s")
    else:
        rates = [_number(e, "rarity_per_second", path) for e in eps]
        _check(min(rates) >= 0, path, "negative rarity per second")
        for e, y, r, rate in zip(eps, ys, rewards, rates):
            rank = 1 + len({v for outcome, v in zip(ys, rates) if outcome == y and v > rate})
            _check(_int(e, "rank_in_outcome", path) == rank and math.isclose(r, y + .1 * rank, abs_tol=1e-12),
                   path, "reward disagrees with the within-outcome ECOD/s rank")
    return sum(ys), len(set(rewards)) == 1


def _train(directory, cfg, arm, hashes, paired_schedule):
    groups = [f"group{i:03}" for i in range(BUDGETS[-1] // GROUP_SIZE)]
    _check({p.name for p in (directory / "train").glob("group*")} == set(groups), directory / "train",
           "missing or unexpected training groups")
    counts = {kind: {"attempted": 0, "updated": 0} for kind in ("all_success", "all_failure", "mixed")}
    step = updated = 0
    checkpoints = {0: 0}
    for i, name in enumerate(groups):
        folder = directory / "train" / name
        path = folder / "group.json"
        g = _read(path)
        _check((g.get("phase"), g.get("arm"), g.get("task")) == ("train", arm, f"libero_spatial:{cfg['task_index']}"),
               path, "training phase, arm or task mismatch")
        _check((_int(g, "group_index", path), _int(g, "policy_step", path)) == (i, step), path,
               "training group index or optimizer step mismatch")
        if arm == DIRECT:
            _check(g.get("reward_mode") == "negative_ecod_per_second" and g.get("rarity_measure") == "per_second"
                   and g.get("lamb") == 0, path, "wrong direct reward mode")
        init, seed = _int(g, "init_id", path), _int(g, "seed", path)
        _check(seed == _group_seed(cfg["seed"], 1, i), path, "training seed does not match config")
        _check(init not in cfg["eval_ids"], path, "training start leaks into held-out starts")
        if "train_ids" in cfg:
            _check(init == cfg["train_ids"][i], path, "wrong training start")
        _check(paired_schedule.setdefault(i, (init, seed)) == (init, seed), path, "training schedules differ by arm")
        eps = _episodes(g, GROUP_SIZE, path)
        slots = set()
        for e in eps:
            j, s, slot = _identity(e, cfg["task_index"], hashes, path)
            _check((j, s) == (init, seed) and slot not in slots and _int(e, "rollout", path) == slot,
                   path, "training episode init, seed or slot mismatch")
            slots.add(slot)
        successes, constant = _validate_rewards(arm, eps, path)
        kind = {0: "all_failure", GROUP_SIZE: "all_success"}.get(successes, "mixed")
        counts[kind]["attempted"] += 1

        path = folder / "update.json"
        log = _read(path)
        reason = "constant_reward" if constant else None
        _check("skipped" in log and log["skipped"] == reason, path, "only constant rewards may skip an update")
        epochs = log.get("epochs")
        _check(isinstance(epochs, list) and (len(epochs) == 0 if constant else len(epochs) > 0),
               path, "epoch count disagrees with skip")
        if not constant and "epochs" in cfg:
            _check(len(epochs) == cfg["epochs"], path, "epoch count disagrees with config")
        updated += int(not constant)
        counts[kind]["updated"] += int(not constant)
        step += len(epochs)
        _check(_int(log, "policy_step", path) == step, path, "inconsistent optimizer step history")
        budget = (i + 1) * GROUP_SIZE
        if budget in BUDGETS:
            checkpoints[budget] = step
    return {
        "train_rollouts": BUDGETS[-1], "train_rollouts_in_updates": GROUP_SIZE * updated,
        "discarded_train_rollouts": BUDGETS[-1] - GROUP_SIZE * updated, "optimizer_steps": step,
        "groups_by_outcome": counts,
        "homogeneous_groups_updated": counts["all_success"]["updated"] + counts["all_failure"]["updated"],
    }, checkpoints


def _cost(curves, threshold):
    # Exact comparisons matter when the finite held-out count lands on the target.
    first = {arm: min((b for b, value in curve.items() if value >= threshold), default=None)
             for arm, curve in curves.items()}
    b, r = (first[arm] for arm in ARMS)
    return {"target_success": float(threshold), "first_measured_budget": first,
            "rollouts_saved_by_rank": None if b is None or r is None else b - r}


def _run(root, hashes):
    path = root / "config.json"
    cfg = _read(path)
    seed, task = _int(cfg, "seed", path), _int(cfg, "task_index", path)
    ids = _ids(cfg, "eval_ids", path)
    _check(_int(cfg, "group_size", path) == GROUP_SIZE, path, "expected group_size=6")
    if "train_groups" in cfg:
        _check(_int(cfg, "train_groups", path) * GROUP_SIZE == BUDGETS[-1], path, "incorrect train_groups")
    if "train_ids" in cfg:
        _check(not set(_ids(cfg, "train_ids", path)).intersection(ids), path, "overlapping train/eval starts")
        _check(len(cfg["train_ids"]) == BUDGETS[-1] // GROUP_SIZE, path, "expected six training starts")
    if "epochs" in cfg:
        _check(_int(cfg, "epochs", path) > 0, path, "epochs must be positive")
    if "eval_budgets" in cfg:
        _check(cfg["eval_budgets"] == list(BUDGETS), path, "wrong eval_budgets")
    if "eval_attempts_per_start" in cfg:
        _check(_int(cfg, "eval_attempts_per_start", path) == len(SLOTS), path, "wrong eval_attempts_per_start")
    expected_keys = None
    if "eval_seed" in cfg:
        eval_seed = _int(cfg, "eval_seed", path)
        _check(len(ids) % GROUP_SIZE == 0, path, "incomplete eval tile")
        expected_keys = {(init, s): (_group_seed(eval_seed, 2, (s * len(ids) + i) // GROUP_SIZE), i % GROUP_SIZE)
                         for s in SLOTS for i, init in enumerate(ids)}
    artifacts = set()
    keys, base = _eval(root / "base_eval.json", 0, 0, cfg, hashes, artifacts, expected_keys)
    n = int(base.size)
    curves, arms, endpoint, schedule = {}, {}, {}, {}
    for arm in ARMS:
        directory = root / arm
        path = directory / "result.json"
        result = _read(path)
        training, steps = _train(directory, cfg, arm, hashes, schedule)
        _check(_int(result, "train_rollouts", path) == BUDGETS[-1]
               and _int(result, "optimizer_steps", path) == steps[BUDGETS[-1]],
               path, "result train_rollouts or optimizer_steps inconsistent with training records")
        curve = {}
        points = []
        for budget in BUDGETS:
            matrix = base if budget == 0 else _eval(directory / f"eval_{budget}.json", budget, steps[budget],
                                                    cfg, hashes, artifacts, keys)[1]
            successes = int(matrix.sum())
            curve[budget] = Fraction(successes, n)
            points.append(dict(budget=budget, optimizer_steps=steps[budget], successes=successes, episodes=n,
                               success_rate=float(curve[budget])))
        for field, measured in (("held_out_episodes", n), ("held_out_successes", points[-1]["successes"])):
            if field in result:
                _check(_int(result, field, path) == measured, path, f"{field} inconsistent with final evaluation")
        curves[arm] = curve
        arms[arm] = dict(training=training, learning_curve=points)
        endpoint[arm] = matrix
    state_hashes = [sha for (t, _), sha in hashes.items() if t == task]
    _check(len(set(state_hashes)) == len(state_hashes), root, "different start IDs share a settled state hash")
    target = curves[BINARY][0] + Fraction(1, 10)
    primary_cost = _cost(curves, target)
    secondary_cost = _cost(curves, max(curves[BINARY].values()))
    deltas = (endpoint[RANK] - endpoint[BINARY]).mean(axis=1)
    interval = None
    if len(ids) > 1:
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        draws = rng.choice(deltas, size=(N_RESAMPLES, len(ids)), replace=True)
        interval = np.quantile(draws.mean(axis=1), [.025, .975]).tolist()
    starts = [{"init_state_id": init, "init_state_sha256": hashes[task, init],
               "rng_by_eval_slot": [dict(eval_slot=s, group_seed=keys[init, s][0], rng_slot=keys[init, s][1])
                                    for s in SLOTS],
               "endpoint_outcomes": {arm: endpoint[arm][i].tolist() for arm in ARMS},
               "rank_minus_binary": float(deltas[i])} for i, init in enumerate(ids)]
    saved = primary_cost["rollouts_saved_by_rank"]
    post_eval = n * (len(BUDGETS) - 1)
    exposure = dict(matched_eval_starts=len(ids), matched_eval_slots=n, shared_base_eval_episodes=n,
                    post_training_eval_episodes_by_arm=dict.fromkeys(ARMS, post_eval),
                    distinct_eval_episodes=n + len(ARMS) * post_eval, total_train_rollouts=len(ARMS) * BUDGETS[-1])
    exposure["total_generated_episodes"] = exposure["distinct_eval_episodes"] + exposure["total_train_rollouts"]
    return dict(task_index=task, seed=seed, eval_seed=cfg.get("eval_seed"), base_success_rate=float(curves[BINARY][0]),
                arms=arms, endpoint_paired_starts=starts, exposure=exposure,
                primary=dict(budget=BUDGETS[-1], rank_minus_binary_success=float(deltas.mean()),
                             paired_start_bootstrap_95=interval),
                cost_to_base_plus_10pp=primary_cost, secondary_cost_to_binary_peak=secondary_cost,
                observed_joint_improvement=bool(deltas.mean() > 0 and saved is not None and saved > 0))


def _seed_mean(runs):
    """Cost of the mean learning curve (not mean cost among seeds that reach a target)."""
    curves = {}
    for arm in ARMS:
        curves[arm] = {
            b: sum(Fraction(p["successes"], p["episodes"]) for r in runs
                   for p in r["arms"][arm]["learning_curve"] if p["budget"] == b) / len(runs)
            for b in BUDGETS
        }
    difference = curves[RANK][36] - curves[BINARY][36]
    primary_cost = _cost(curves, curves[BINARY][0] + Fraction(1, 10))
    saved = primary_cost["rollouts_saved_by_rank"]
    # Same held-out starts under all training seeds: average differences by
    # start first, not as though there were twice as many independent starts.
    by_seed = [{s["init_state_id"]: s["rank_minus_binary"] for s in r["endpoint_paired_starts"]} for r in runs]
    interval = None
    if len(by_seed[0]) > 1 and all(set(x) == set(by_seed[0]) for x in by_seed):
        ds = np.array([np.mean([v[i] for v in by_seed]) for i in sorted(by_seed[0])])
        resamples = np.random.default_rng(BOOTSTRAP_SEED).choice(ds, size=(N_RESAMPLES, len(ds)))
        interval = np.quantile(resamples.mean(axis=1), [.025, .975]).tolist()
    return dict(training_seeds=sorted(r["seed"] for r in runs),
                learning_curves={a: {str(b): float(f) for b, f in v.items()} for a, v in curves.items()},
                final_rank_minus_binary=float(difference), paired_start_bootstrap_95=interval,
                cost_to_base_plus_10pp=primary_cost, secondary_cost_to_binary_peak=_cost(curves, max(curves[BINARY].values())),
                observed_joint_improvement=difference > 0 and saved is not None and saved > 0)


def _figure(path, task, runs):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    fig = Figure(figsize=(7, 3.7 * len(runs) + .4), constrained_layout=True)
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(runs), 1, squeeze=False)
    for (ax,), run in zip(axes, runs):
        for arm, label, style, color in [(BINARY, "Outcome only", "o-", "#346699"),
                                         (RANK, "Outcome + ECOD/s rank", "s--", "#bf571e")]:
            points = run["arms"][arm]["learning_curve"]
            ax.plot(BUDGETS, [p["success_rate"] for p in points], style, label=label, color=color, lw=2)
        target = run["cost_to_base_plus_10pp"]["target_success"]
        ax.axhline(target, color=".45", linestyle=":", label="Base + 10 percentage points")
        ax.grid(axis="y", alpha=.2)
        ax.set(xticks=BUDGETS, ylim=(-.035, max(1, target) + .035), ylabel="Held-out binary success",
               title=f"Seed {run['seed']} · {run['exposure']['matched_eval_starts']} held-out starts × 2 attempts")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(loc="best", fontsize=8)
    fig.suptitle(f"LIBERO Spatial task {task} · keep-all training")
    fig.supxlabel("All generated training trajectories (including skipped updates)")
    fig.savefig(path, dpi=150)


def analyze(roots, output):
    """Validate all requested runs before publishing any figure or summary."""
    roots = list(map(Path, roots))
    _check(roots, "roots", "at least one task/seed root is required")
    hashes, grouped, seen = {}, defaultdict(list), set()
    for root in roots:
        run = _run(root, hashes)
        identity = run["task_index"], run["seed"]
        _check(identity not in seen, root, f"duplicate task/seed {identity}")
        seen.add(identity)
        grouped[identity[0]].append(run)
    tasks = [{"task_index": task, "runs": sorted(grouped[task], key=lambda r: r["seed"]),
              "seed_mean": _seed_mean(grouped[task]),
              "figure": f"learning_curve_task_{task}.png"} for task in sorted(grouped)]
    runs = [r for t in tasks for r in t["runs"]]
    exposure = {key: sum(r["exposure"][key] for r in runs)
                for key in ("total_train_rollouts", "shared_base_eval_episodes", "distinct_eval_episodes",
                            "total_generated_episodes")}
    exposure["discarded_train_rollouts"] = sum(r["arms"][arm]["training"]["discarded_train_rollouts"]
                                               for r in runs for arm in ARMS)
    report = {
        "arms": list(ARMS), "training_budgets": list(BUDGETS), "tasks": tasks,
        "exposure_across_input_runs": exposure,
        "runs_with_observed_joint_improvement": sum(r["observed_joint_improvement"] for r in runs),
        "total_task_seed_runs": len(seen),
        "method": {
            "primary": "Rank minus outcome-only held-out binary success at exactly 36 generated training trajectories. "
                       "Pair both slots within start, then weight starts equally. Seeds and tasks are reported separately.",
            "uncertainty": f"Descriptive paired-start percentile interval: {N_RESAMPLES} bootstrap resamples "
                           f"(seed {BOOTSTRAP_SEED}). Conditional on these policies, not across training seeds.",
            "cost": "First measured budget meeting the shared base rate + 10 percentage points. No interpolation "
                    "or ceiling clamp; null means unreached. Signed savings = binary cost minus rank cost when both reached.",
            "secondary": "Same rule at the highest observed binary rate, including the zero-cost shared baseline.",
            "joint": "Descriptive, per task/seed only: positive primary difference AND positive measured savings "
                     "at the base + 10pp target. Secondary peaks do not establish joint improvement.",
            "seed_mean": "Per-task snapshot of equally weighted seed curves. Compare costs on the mean curve at the "
                         "same generated-rollout budget per seed, without dropping runs that miss the target. The "
                         "paired interval resamples held-out starts jointly across these seeds, not training seeds.",
            "exposure": "Counts completed task/seed roots only; separate task-screening episodes are not included. "
                        "The two arms share one base evaluation per root. Each later arm/checkpoint ran its own "
                        "held-out episodes on the same RNG keys. Only training draws, including discarded draws, "
                        "enter rollout cost.",
        },
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        for task in tasks:
            _figure(stage / task["figure"], task["task_index"], task["runs"])
        (stage / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        for name in [t["figure"] for t in tasks] + ["summary.json"]:
            (stage / name).replace(output / name)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path, help="Completed keep-all task/seed experiment roots")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        analyze(args.roots, args.output)
    except ValueError as exc:
        parser.exit(1, f"Efficiency comparison not written: {exc}\n")
    print(f"Wrote {args.output / 'summary.json'} and per-task learning curves")


if __name__ == "__main__":
    main()
