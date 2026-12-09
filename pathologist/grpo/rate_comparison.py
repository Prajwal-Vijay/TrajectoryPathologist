"""Compare all six completed pilot arms: python -m pathologist.grpo.rate_comparison ROOT."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


RULES = {"mixed": ("binary", "ecod", "ecod_rate"), "all": ("binary_all", "ecod_all", "ecod_rate_all")}
BOOTSTRAP_SEED = 1287
N_RESAMPLES = 10000


def _read(path):
    if not path.is_file():
        raise ValueError(f"{path}: missing required pilot artifact")
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON") from exc


def _require(condition, where, message):
    if not condition:
        raise ValueError(f"{where}: {message}")


def _number(record, key, where):
    value = record.get(key)
    _require(type(value) in (float, int) and math.isfinite(value), where, f"invalid {key}")
    return value


def _count(record, key, where, minimum=0):
    value = record.get(key)
    _require(type(value) is int and value >= minimum, where, f"invalid {key}")
    return value


def _schedules(cfg, path):
    ids = {}
    for phase in ("cal", "train", "eval"):
        seq = cfg.get(f"{phase}_ids")
        _require(isinstance(seq, list) and seq and all(type(i) is int and i >= 0 for i in seq)
                 and len(set(seq)) == len(seq), path, f"invalid {phase}_ids")
        ids[phase] = seq
    _require(len(set().union(*ids.values())) == sum(map(len, ids.values())), path, "overlapping splits")
    seed = _count(cfg, "seed", path)
    # Same SeedSequence keys as experiment.schedule; no PyTorch or simulator needed to read the report.
    return {phase: [(ids[phase][i % len(ids[phase])],
                     int(np.random.SeedSequence([seed, prefix, i]).generate_state(1)[0])) for i in range(n)]
            for phase, prefix, n in (("train", 1, _count(cfg, "train_groups", path, 1)),
                                     ("eval", 2, len(ids["eval"])))}


def _rate_bonus(ep, scale, weight, where):
    area = _number(ep, "area", where)
    span = _number(ep, "scored_duration_s", where)
    _require(area >= 0 and span > 0, where, "invalid area or scored_duration_s")
    rate = area / span
    _require(math.isfinite(rate), where, "nonfinite area per scored second")
    quality = scale / (scale + rate)
    for key, expected in (("rarity_per_second", rate), ("quality", quality),
                          ("reward", ep["success"] + weight * quality)):
        if key == "rarity_per_second" and key not in ep:
            continue
        _require(math.isclose(_number(ep, key, where), expected, rel_tol=1e-9, abs_tol=1e-12),
                 where, f"{key} disagrees with area per scored second")


def _group(folder, phase, arm, cfg, index, pair, step, hashes, rate_scales):
    init, seed = pair
    g = _read(folder / "group.json")
    rate_arm = arm in ("ecod_rate", "ecod_rate_all")
    weight = cfg["bonus_weight"] if arm.startswith("ecod") else 0
    for key, expected in (("phase", phase), ("arm", arm), ("task", f"libero_spatial:{cfg['task_index']}"),
                          ("group_index", index), ("init_id", init), ("seed", seed), ("policy_step", step),
                          ("lamb", weight)):
        _require(g.get(key) == expected, folder, f"expected {key}={expected}, got {g.get(key)}")
    _require(g.get("rarity_measure", "area") == ("per_second" if rate_arm else "area"),
             folder, "wrong or missing rarity_measure")
    if rate_arm:
        scale = _number(g, "scale", folder)
        _require(scale > 0 and scale == rate_scales.setdefault("per_second", scale), folder,
                 "rate scale must be positive and identical across groups and rate arms")

    size = cfg["group_size"]
    eps = g.get("episodes")
    _require(isinstance(eps, list) and len(eps) == size, folder, "incomplete episode group")
    slots = {}
    for ep in eps:
        slot = _count(ep, "rng_slot", folder)
        where = f"{folder}, slot {slot}"
        _require(slot < size and slot not in slots and _count(ep, "rollout", where) == slot,
                 where, "duplicate, out-of-range or mismatched rollout/RNG slot")
        _require(ep.get("group_seed") == seed and ep.get("init_state_id", init) == init,
                 where, "episode seed or initial state disagrees with schedule")
        if "init_state_sha256" in ep:
            h = ep["init_state_sha256"]
            _require(isinstance(h, str) and h and hashes.setdefault(init, h) == h,
                     where, f"initial state hash mismatch for ID {init}")
        outcome = ep.get("success")
        _require(outcome in (0, 1), where, "success must be a binary simulator outcome")
        if "termination" in ep:
            allowed = ("success",) if outcome else ("horizon", "simulator_done")
            _require(ep["termination"] in allowed, where, "termination disagrees with simulator outcome")
        if rate_arm and phase == "train":
            _rate_bonus(ep, scale, weight, where)
        slots[slot] = ep
    return [slots[i] for i in range(size)]


def _arm(root, arm, cfg, schedules, hashes, rate_scales):
    directory = root / arm
    path = directory / "result.json"  # Written by the trainer only after the last eval group.
    result = _read(path)
    endpoint = _count(result, "optimizer_steps", path)
    budget = _count(result, "train_rollouts", path)
    size = cfg["group_size"]
    _require(budget == size * len(schedules["train"]), path, "train rollout budget disagrees with config")
    step = updated = 0
    outcomes = []
    for phase, schedule in schedules.items():
        folders = {f"group{i:03}" for i in range(len(schedule))}
        _require({p.name for p in (directory / phase).glob("group*")} == folders, directory / phase,
                 "missing or unexpected group directories")
        for i, pair in enumerate(schedule):
            folder = directory / phase / f"group{i:03}"
            eps = _group(folder, phase, arm, cfg, i, pair, step if phase == "train" else endpoint,
                         hashes, rate_scales)
            ys = [int(e["success"]) for e in eps]
            if phase == "eval":
                outcomes.append(ys)
                continue
            # One optimizer step per epoch, except for the original group skip rules.
            skip = None
            if not arm.endswith("_all") and len(set(ys)) == 1:
                skip = "homogeneous_outcome"
            elif len({_number(e, "reward", folder) for e in eps}) == 1:
                skip = "constant_reward"
            log = _read(folder / "update.json")
            n = 0 if skip else cfg["epochs"]
            _require(log["skipped"] == skip and len(log["epochs"]) == n, folder, "unexpected group update")
            step += n
            updated += int(n > 0)
            _require(log["policy_step"] == step, folder, "inconsistent optimizer step history")
    _require(step == endpoint, path, "optimizer_steps disagrees with final training update")
    successes = sum(map(sum, outcomes))
    _require(_count(result, "held_out_episodes", path) == len(outcomes) * size
             and _count(result, "held_out_successes", path) == successes, path,
             "held-out totals disagree with eval outcomes")
    stats = dict(optimizer_steps=endpoint, train_rollouts=budget, updated_train_groups=updated,
                 held_out_episodes=len(outcomes) * size, held_out_successes=successes)
    if arm in ("ecod_rate", "ecod_rate_all"):
        stats.update(verified_training_bonuses=budget, rarity_measure="per_second", scale=rate_scales["per_second"])
    return np.array(outcomes), stats


def _estimate(start_values, draws):
    return {"mean": float(start_values.mean()),
            "start_bootstrap_95": (np.quantile(start_values[draws].mean(axis=1), [.025, .975]).tolist()
                                   if len(start_values) > 1 else None)}


def _compare(root):
    path = root / "config.json"
    cfg = _read(path)
    size = _count(cfg, "group_size", path, 2)
    _count(cfg, "epochs", path, 1)
    _count(cfg, "task_index", path)
    _require(0 < _number(cfg, "bonus_weight", path) < 1, path, "expected 0 < bonus_weight < 1")
    schedules = _schedules(cfg, path)
    starts = [{"init_id": i, "group_seed": s, "outcomes_by_arm": {}} for i, s in schedules["eval"]]
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(starts), size=(N_RESAMPLES, len(starts)))
    hashes, scales, arms, contrasts = {}, {}, {}, {}
    for rule, trio in RULES.items():
        matrices = {}
        for arm in trio:
            matrix, stats = _arm(root, arm, cfg, schedules, hashes, scales)
            matrices[arm] = matrix
            arms[arm] = {**stats, **_estimate(matrix.mean(axis=1), draws)}
            for start, ys in zip(starts, matrix):
                start["outcomes_by_arm"][arm] = ys.tolist()  # Ordered by RNG slot, not file order.
        binary, raw, rate = trio
        contrasts[rule] = {}
        for label, other in (("rate_minus_raw", raw), ("rate_minus_binary", binary)):
            deltas = (matrices[rate] - matrices[other]).mean(axis=1)
            contrasts[rule][label] = {"arms": [rate, other], "start_deltas": deltas.tolist(),
                                      **_estimate(deltas, draws)}
    for start in starts:
        start["init_state_sha256"] = hashes.get(start["init_id"])
    return {"task": f"libero_spatial:{cfg['task_index']}", "n_starts": len(starts), "group_size": size,
            "training_seed": cfg["seed"], "rng_slots": list(range(size)), "starts": starts,
            "arms": arms, "contrasts": contrasts,
            "method": "Final simulator success (0/1). Pair slots within each scheduled start and seed, "
                      "average within start, then weight starts equally. Deltas are absolute probability "
                      "differences in the listed start order. Descriptive 95% percentile bootstrap over "
                      "whole starts, conditional on these policies; not uncertainty across training seeds.",
            "bootstrap_resamples": N_RESAMPLES, "bootstrap_seed": BOOTSTRAP_SEED}


def _figure(path, report):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    fig = Figure(figsize=(9, 5.3), constrained_layout=True)
    FigureCanvasAgg(fig)
    left, right = fig.subplots(1, 2)
    colors = ("#226a92", "#b2521b")
    for j, ((rule, trio), color) in enumerate(zip(RULES.items(), colors)):
        dy = (j - .5) * .28
        for ax, estimates in ((left, [report["arms"][arm] for arm in trio]),
                              (right, list(report["contrasts"][rule].values()))):
            for idx, stat in enumerate(estimates):
                y = -idx + dy
                if ax is right:
                    ax.scatter(np.array(stat["start_deltas"]) * 100, y + np.linspace(-.05, .05, report["n_starts"]),
                               s=12, color=color, alpha=.30)
                if stat["start_bootstrap_95"] is not None:
                    ax.hlines(y, *np.multiply(stat["start_bootstrap_95"], 100), color=color, lw=2)
                ax.plot(stat["mean"] * 100, y, "o", color=color, label=rule if idx == 0 else None)
    left.set(yticks=[0, -1, -2], yticklabels=["Binary", "ECOD area", "ECOD / s"],
             ylim=(-2.5, .5), xlim=(-2, 102), xlabel="Held-out success", title="Final checkpoint")
    left.xaxis.set_major_formatter(PercentFormatter(100))
    left.legend(title="Training groups", loc="best")
    right.axvline(0, color=".6", lw=1, zorder=0)
    right.set(yticks=[0, -1], yticklabels=["Rate − area", "Rate − binary"], ylim=(-1.5, .5),
              xlabel="Success difference (percentage points)", title="Paired differences")
    for ax in (left, right):
        ax.grid(axis="x", alpha=.2)
    fig.suptitle(f"{report['task']}  ·  {report['n_starts']} held-out starts × {report['group_size']} slots\n"
                 "Lines: descriptive 95% start bootstrap   ·   faint dots: individual paired starts")
    arms = report["arms"]
    steps = "; ".join(f"{rule}: " + " / ".join(str(arms[a]["optimizer_steps"]) for a in trio)
                      for rule, trio in RULES.items())
    fig.supxlabel(f"{arms['binary']['train_rollouts']} training rollouts per arm"
                  f"   ·   Optimizer steps (binary / area / rate) — {steps}", fontsize=9)
    fig.savefig(path, dpi=150)


def analyze(root):
    """Validate the complete run before publishing either output; never analyze a partial intersection."""
    root = Path(root)
    report = _compare(root)
    output = root / "analysis_per_second"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        _figure(stage / "heldout_success.png", report)
        (stage / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        for name in ("heldout_success.png", "summary.json"):
            (stage / name).replace(output / name)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    try:
        analyze(args.root)
    except (ValueError, KeyError) as exc:
        parser.exit(1, f"Comparison not written: {exc}\n")
    print(f"Wrote {args.root / 'analysis_per_second'}/{{heldout_success.png,summary.json}}")


if __name__ == "__main__":
    main()
