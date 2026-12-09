"""Held-out GRPO pilot comparisons. Run ``python -m pathologist.grpo.analysis ROOT``."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from .metric_profile import select_metric_features
from .reward import Trajectory, score_group


RULES = {"mixed": ("binary", "ecod"), "all": ("binary_all", "ecod_all")}
ARMS = tuple(arm for arms in RULES.values() for arm in arms)
METHODS = {
    "group": "Group ECOD quality",
    "fixed": "Calibration-reference ECOD quality",
    "equal_episode": "Equal-episode pool ECOD quality",
    "duration": "Shorter episode",
    "normalized_area": "Lower group ECOD area / scored second",
    "mean_jerk": "Lower mean jerk magnitude",
}


@dataclass
class Group:
    directory: Path
    phase: str
    arm: str
    task: str
    init_id: int
    seed: int
    step: int
    scale: float
    lamb: float
    episodes: list
    metric_profile: str = "full"

    @property
    def start(self):
        return (self.task, self.init_id)

    @property
    def cell(self):
        return (*self.start, self.seed)

    def trajectories(self):
        files = {}
        for path in (self.directory / "rollouts").glob("*/trajectory.npz"):
            index = int(path.parent.name)
            if index in files:
                raise ValueError(f"{self.directory}: duplicate rollout file {index}")
            files[index] = path
        paths = []
        trajectories = []
        for ep in self.episodes:
            index = int(ep["rollout"])
            if index not in files:
                raise ValueError(f"{self.directory}: missing trajectory.npz for rollout {index}")
            path = files[index]
            with np.load(path, allow_pickle=False) as data:
                metrics = {k[8:]: data[k] for k in data if k.startswith("metric__")}
                trajectories.append(Trajectory(data["timestamps"], select_metric_features(metrics, self.metric_profile),
                                               bool(ep["success"])))
            paths.append(path)
        return trajectories, paths


def _read_groups(root):
    groups = []
    config = root / "config.json"
    expected_profile = json.loads(config.read_text()).get("metric_profile", "full") if config.exists() else None
    directories = [(root / "calibration", "calibration", "calibration")]
    directories += [(root / a / p, p, a) for a in ARMS for p in ("train", "eval")]
    for directory, phase, arm in directories:
        for path in sorted(directory.glob("group*/group.json")):
            data = json.loads(path.read_text())
            if data["phase"] != phase or (phase != "calibration" and data["arm"] != arm):
                raise ValueError(f"{path}: phase or arm disagrees with directory")
            episodes = data["episodes"]
            profile = data.get("metric_profile", "full")
            if expected_profile is not None and profile != expected_profile:
                raise ValueError(f"{path}: metric profile disagrees with experiment config")
            if not episodes or any(ep["success"] not in (0, 1) for ep in episodes):
                raise ValueError(f"{path}: expected rollouts with binary simulator success")
            if len({int(ep["rollout"]) for ep in episodes}) != len(episodes):
                raise ValueError(f"{path}: duplicate rollout ID")
            groups.append(Group(path.parent, phase, arm, str(data["task"]), int(data["init_id"]),
                                int(data["seed"]), int(data["policy_step"]), float(data["scale"]),
                                float(data["lamb"]), episodes, profile))
    if not groups:
        raise ValueError(f"{root}: no completed pilot group manifests found")
    seen = {g.start for g in groups if g.phase != "eval"}
    leaked = sorted(seen & {g.start for g in groups if g.phase == "eval"})
    if leaked:
        raise ValueError(f"Eval starts also present in calibration or training: {leaked}")
    return groups


def _estimate(start_values):
    """Equal-start mean; percentile bootstrap resamples whole starts, never episodes."""
    xs = np.asarray(list(start_values), dtype=float)
    n = len(xs)
    mean = float(xs.mean()) if n else None
    ci = None
    if n >= 2:
        rng = np.random.default_rng(1287)
        samples = np.concatenate([rng.choice(xs, (100, n)).mean(axis=1) for _ in range(40)])
        ci = list(map(float, np.quantile(samples, [.025, .975])))
    return {"mean": mean, "start_bootstrap_95": ci, "n_starts": n}


def _by_start(cells):
    starts = defaultdict(list)
    for (task, init_id, seed), rate in sorted(cells.items()):
        starts[task, init_id].append(rate)
    return {start: float(np.mean(rates)) for start, rates in starts.items()}


def _endpoints(groups):
    # A seed can finish at a different update count if groups were skipped.
    # Do not silently average different checkpoints into a single endpoint.
    last = {}
    for g in groups:
        if g.phase == "eval":
            key = (g.arm, g.task, g.seed)
            last[key] = max(last.get(key, g.step), g.step)
    final = [g for g in groups if g.phase == "eval" and g.step == last[g.arm, g.task, g.seed]]
    cells = {}
    rates = {}
    for arm in ARMS:
        totals = defaultdict(Counter)
        for g in final:
            if g.arm == arm:
                totals[g.cell].update(n=len(g.episodes), successes=sum(ep["success"] for ep in g.episodes))
        cells[arm] = {k: v["successes"] / v["n"] for k, v in totals.items()}
        rates[arm] = {
            **_estimate(_by_start(cells[arm]).values()),
            "n_cells": len(totals), "n_rollouts": sum(v["n"] for v in totals.values()),
            "cells": [{"task": t, "init_id": i, "seed": s, **v} for (t, i, s), v in sorted(totals.items())],
        }
    contrasts = {}
    for rule, (binary, shaped) in RULES.items():
        b, s = cells[binary], cells[shaped]
        matched = sorted(b.keys() & s.keys())
        diff = _by_start({k: s[k] - b[k] for k in matched})
        # Also show the less controlled start-only comparison, never mixed with exact pairs.
        bs, ss = _by_start(b), _by_start(s)
        contrasts[rule] = {
            "binary_arm": binary, "shaped_arm": shaped, "paired": _estimate(diff.values()),
            "n_matched_cells": len(matched), "n_unmatched_binary_cells": len(b) - len(matched),
            "n_unmatched_shaped_cells": len(s) - len(matched),
            "paired_start_deltas": [{"task": t, "init_id": i, "delta": v} for (t, i), v in diff.items()],
            "start_only": _estimate(ss[k] - bs[k] for k in sorted(bs.keys() & ss.keys())),
        }
    return final, {
        "checkpoints": [{"arm": a, "task": t, "seed": s, "policy_step": step}
                        for (a, t, s), step in sorted(last.items())],
        "rates": rates, "shaped_minus_binary": contrasts,
        "n_earlier_eval_groups_omitted": sum(g.phase == "eval" for g in groups) - len(final),
    }


def _finite(x):
    return x is not None and math.isfinite(float(x))


def _mean_magnitude(metrics, names):
    for name in names:
        if name in metrics:
            x = np.asarray(metrics[name], dtype=float)
            mag = np.abs(x) if x.ndim == 1 else np.linalg.norm(x, axis=1)
            return float(np.mean(mag)), name
    return None, None


def _offline_rows(root, group, reference):
    trajectories, paths = group.trajectories()
    kwargs = {"scale": group.scale, "bonus_weight": group.lamb}
    pooled = score_group(trajectories, **kwargs)
    equal = score_group(trajectories, equal_episode_weight=True, **kwargs)
    fixed = score_group(trajectories, reference=reference, **kwargs) if reference else None
    rows = []
    for i, (tr, ep, path) in enumerate(zip(trajectories, group.episodes, paths)):
        span = float(tr.timestamps[-1] - tr.timestamps[0])
        jerk, jerk_metric = _mean_magnitude(tr.metrics, ("eef_translational_jerk", "eef_linear_jerk",
                                                         "jerk", "motion_smoothness"))
        speed, speed_metric = _mean_magnitude(tr.metrics, ("eef_linear_velocity_spike", "eef_linear_speed",
                                                           "eef_translational_speed", "eef_translational_stalling",
                                                           "stalling"))
        duration, progress = ep.get("duration_s"), ep.get("progress")
        # Duration-only uses the full episode. Normalized area uses only the actual
        # integration interval, which can start later due to derivative warm-up.
        if not _finite(duration) or duration < 0:
            raise ValueError(f"{path}: invalid episode duration")
        rows.append({
            "trajectory": str(path.relative_to(root)), "task": group.task, "arm": group.arm,
            "init_id": group.init_id, "seed": group.seed, "policy_step": group.step,
            "success": bool(ep["success"]), "progress": float(progress) if _finite(progress) else None,
            "duration_s": float(duration), "scored_span_s": span, "area": float(pooled[i].area),
            "fixed_area_per_s": float(fixed[i].area) / span if fixed is not None else None,
            "mean_jerk": jerk, "jerk_metric": jerk_metric, "mean_speed": speed, "speed_metric": speed_metric,
            "simulator_flags": {k: ep[k] for k in ("lifted_ever", "near_target_ever", "below_table_ever",
                                                   "lost_lift_away_from_plate") if k in ep},
            "scores": {
                "group": float(pooled[i].quality), "equal_episode": float(equal[i].quality),
                "fixed": float(fixed[i].quality) if fixed is not None else None,
                "duration": -float(duration), "normalized_area": -float(pooled[i].area) / span,
                "mean_jerk": -jerk if jerk is not None else None,
            },
        })
    return rows


def _sign(a, b):
    if math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12):
        return 0
    return 1 if a > b else -1


def _pair_counts(rows, method):
    counts = Counter(dict.fromkeys(("all_pairs", "missing", "both_tied", "progress_only_tied",
                                    "score_only_tied", "concordant", "discordant", "comparable"), 0))
    for a, b in combinations(rows, 2):
        counts["all_pairs"] += 1
        p, q = (a["progress"], b["progress"]), (a["scores"][method], b["scores"][method])
        if not all(_finite(v) for v in (*p, *q)):
            counts["missing"] += 1
            continue
        ps, qs = _sign(*p), _sign(*q)
        if not ps:
            counts["both_tied" if not qs else "progress_only_tied"] += 1
        else:
            counts["comparable"] += 1
            counts["score_only_tied" if not qs else "concordant" if qs == ps else "discordant"] += 1
    return counts


def _concordance(scored):
    results = {}
    for outcome, label in ((False, "failure"), (True, "success")):
        results[label] = {}
        for method in METHODS:
            total = _pair_counts([], method)
            cells = defaultdict(list)
            for g, rows in scored:
                counts = _pair_counts([r for r in rows if r["success"] == outcome], method)
                total.update(counts)
                if counts["comparable"]:
                    c = (counts["concordant"] + .5 * counts["score_only_tied"]) / counts["comparable"]
                    cells[g.start, g.arm, g.seed].append(c)
            starts = defaultdict(list)
            for (start, _, _), groups in sorted(cells.items()):
                starts[start].append(np.mean(groups))
            results[label][method] = {
                "pair_counts": dict(total), "n_eligible_groups": sum(map(len, cells.values())),
                **_estimate(np.mean(v) for v in starts.values()),
            }
    return results


def _inspection(scored):
    """Surface trajectories, not labels: rare successful motion is not evidence of recovery."""
    tasks = defaultdict(list)
    for g, rows in scored:
        tasks[g.task].extend(rows)
    selections = {}
    for task, rows in tasks.items():
        result = {}
        for name, success, key, largest in (
            ("ordinary_failure", False, "fixed_area_per_s", False),
            ("unusual_failure", False, "fixed_area_per_s", True),
            ("unusual_success_inspect_for_recovery", True, "fixed_area_per_s", True),
            ("low_motion_failure", False, "mean_speed", False),
        ):
            pool = sorted((r for r in rows if r["success"] == success and _finite(r[key])),
                          key=lambda r: (-r[key] if largest else r[key], r["trajectory"]))
            result[name] = {
                "ranked_by": key, "direction": "largest" if largest else "smallest",
                "n_eligible": len(pool), "examples": pool[:3],
                "observed_range": [min(r[key] for r in pool), max(r[key] for r in pool)] if pool else None,
            }
        successful = [r for r in rows if r["success"]]
        flagged = [r for r in successful if r["simulator_flags"].get("lost_lift_away_from_plate") is True]
        result["possible_lift_recovery"] = {
            "criterion": "Successful episode with simulator flag lost_lift_away_from_plate; verify the sequence in video.",
            "n_successes_with_flag_recorded": sum("lost_lift_away_from_plate" in r["simulator_flags"]
                                                  for r in successful),
            "n_flagged": len(flagged), "examples": flagged[:3],
        }
        selections[task] = result
    return selections


def _figures(directory, summary):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    def point(ax, x, estimate, factor=1):
        y = estimate["mean"]
        if y is None:
            return
        ci = estimate["start_bootstrap_95"]
        if ci is not None:
            ax.vlines(x, ci[0] * factor, ci[1] * factor, color="#195685", linewidth=2)
        ax.plot(x, y * factor, "o", color="#195685", markersize=7)

    fig = Figure(figsize=(10.5, 5.2), constrained_layout=True)
    FigureCanvasAgg(fig)
    left, right = fig.subplots(1, 2)
    endpoints = summary["heldout_success"]
    visible = [a for a in ARMS if endpoints["rates"][a]["n_starts"]]
    for j, arm in enumerate(visible):
        point(left, j, endpoints["rates"][arm])
    left.set(xticks=range(len(visible)), xticklabels=[f"{a}\nn={endpoints['rates'][a]['n_starts']}" for a in visible],
             title="Final checkpoint by arm", ylabel="Simulator success rate", ylim=(-.05, 1.05))
    left.yaxis.set_major_formatter(PercentFormatter(1))
    right.axhline(0, color=".6", linewidth=1)
    labels, extent = [], 5.
    for rule in RULES:
        contrast = endpoints["shaped_minus_binary"][rule]
        exact = contrast["paired"]["n_starts"] > 0
        estimate = contrast["paired" if exact else "start_only"]
        if not estimate["n_starts"]:
            continue
        j = len(labels)
        deltas = contrast["paired_start_deltas"] if exact else []
        extent = max([extent, abs(100 * estimate["mean"])]
                     + [abs(100 * d["delta"]) for d in deltas]
                     + [abs(100 * x) for x in (estimate["start_bootstrap_95"] or [])])
        right.scatter([j + .12] * len(deltas), [100 * d["delta"] for d in deltas], color=".6", s=15)
        point(right, j, estimate, 100)
        labels.append(f"{rule}\n{'start + seed' if exact else 'start only'}\nn={estimate['n_starts']}")
    right.set(xticks=range(len(labels)), xticklabels=labels, xlim=(-.5, max(.5, len(labels)-.5)),
              ylim=(-extent*1.1, extent*1.1),
              title="Shaped minus binary success", ylabel="Difference (percentage points)")
    fig.suptitle("Held-out task success · n = distinct starts\n"
                 "Bars: 95% start bootstrap (n ≥ 2); gray dots: paired start differences; blank: no estimate")
    fig.savefig(directory / "heldout_success.png", dpi=150)

    fig = Figure(figsize=(12, 5.5), constrained_layout=True)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2, sharey=True)
    for ax, outcome in zip(axes, ("failure", "success")):
        ax.axhline(.5, color=".6", linestyle="--", linewidth=1)
        labels = []
        for j, (method, name) in enumerate(METHODS.items()):
            stat = summary["within_outcome_concordance"][outcome][method]
            point(ax, j, stat)
            labels.append(f"{name}\n{stat['pair_counts']['comparable']} pairs / {stat['n_starts']} starts")
        ax.set(xticks=range(len(labels)), xticklabels=labels, ylim=(-.04, 1.04),
               xlim=(-.5, len(labels) - .5), title=f"Within {outcome} episodes")
        ax.tick_params(axis="x", labelrotation=38, labelsize=8)
        for tick in ax.get_xticklabels():
            tick.set_ha("right")
    axes[0].set_ylabel("Concordance with simulator progress")
    fig.suptitle("Does the score rank held-out episodes of the same outcome?\n"
                 "Within-group pairs only; score ties get ½ credit; no distinct progress → no estimate")
    fig.savefig(directory / "offline_concordance.png", dpi=150)


def _quality_and_examples(root, directory, scored, inspections):
    """Expose the duration confound and show the actual sensor frames behind the extremes."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    written = []
    rows = [r for g, batch in scored if g.arm == "binary" for r in batch]
    if rows:
        fig = Figure(figsize=(7, 4), constrained_layout=True)
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        for y, marker, label in ((True, "o", "Success"), (False, "x", "Failure")):
            sub = [r for r in rows if r["success"] == y]
            if sub:
                ax.scatter([r["duration_s"] for r in sub], [r["scores"]["group"] for r in sub],
                           alpha=.72, marker=marker, label=f"{label} (n={len(sub)})")
        ax.set(title="Does integrated rarity mostly reward shorter rollouts?",
               xlabel="Episode duration (simulated seconds)", ylabel="Quality  c / (c + pooled ECOD area)",
               ylim=(0, 1))
        ax.legend()
        fig.suptitle("Held-out rollouts from the mixed-group binary-reward policy", fontsize=10)
        name = "quality_vs_duration.png"
        fig.savefig(directory / name, dpi=150)
        written.append(name)

    for task, choices in inspections.items():
        candidates = [("Lowest-motion failure", choices["low_motion_failure"]["examples"])]
        if choices["possible_lift_recovery"]["examples"]:
            candidates.append(("Success after a flagged lift loss", choices["possible_lift_recovery"]["examples"]))
        else:
            candidates.append(("Unusually rare successful rollout", choices["unusual_success_inspect_for_recovery"]["examples"]))
        samples = []
        for label, examples in candidates:
            if examples:
                ep = examples[0]
                path = (root / ep["trajectory"]).with_name("frames.npz")
                if path.is_file():
                    with np.load(path, allow_pickle=False) as data:
                        raw = data["agentview_image"]
                        indices = np.linspace(0, len(raw)-1, 5).round().astype(int)
                        samples.append((label, ep, raw[indices, ::-1, ::-1]))
        if samples:
            fig = Figure(figsize=(10.5, 2.45 * len(samples)), constrained_layout=True)
            FigureCanvasAgg(fig)
            subfigs = fig.subfigures(len(samples), 1, squeeze=False)
            for subfig, (label, ep, frames) in zip(subfigs[:, 0], samples):
                subfig.suptitle(f"{label} · {task} · {ep['arm']} · start {ep['init_id']} · "
                                f"{ep['duration_s']:.1f} simulated seconds", fontsize=10)
                for ax, frame, pct in zip(subfig.subplots(1, 5), frames, (0, 25, 50, 75, 100)):
                    ax.imshow(frame)
                    ax.set_title(f"{pct}% of episode", fontsize=8)
                    ax.set_axis_off()
            name = f"inspection_{task.replace(':','_').replace('/','_')}.png"
            fig.savefig(directory / name, dpi=135)
            written.append(name)
    return written


def analyze(root: Path | str) -> dict:
    """Read completed manifests, score held-out trajectories, and write ROOT/analysis."""
    root = Path(root)
    groups = _read_groups(root)
    final, endpoint = _endpoints(groups)
    refs = defaultdict(list)
    training = {}
    for g in groups:
        if g.phase == "calibration":
            refs[g.task].extend(g.trajectories()[0])
        elif g.phase == "train":
            # Inventory of saved groups, not a reconstruction of actual optimizer updates.
            counts = training.setdefault(g.arm, Counter())
            mixed = len({ep["success"] for ep in g.episodes}) > 1
            counts.update(groups=1, rollouts=len(g.episodes), mixed_groups=int(mixed))
    scored = [(g, _offline_rows(root, g, refs.get(g.task))) for g in final]
    summary = {
        "heldout_success": endpoint,
        "saved_train_groups": training,
        "calibration_episodes_by_task": {k: len(v) for k, v in refs.items()},
        "within_outcome_concordance": _concordance(scored),
        "inspection_proxies": _inspection(scored),
        "methods": {
            "endpoint": "Simulator success, latest recorded eval policy_step per (arm, task, seed). "
                        "Pool episodes within (arm, task, init_id, seed); average seeds within starts, "
                        "then equally weight (task, init_id). No train or calibration starts in eval.",
            "contrast": "ECOD-shaped minus success-only within the same sampling rule; paired uses only shared "
                        "(task, init_id, seed). Start-only separately averages each arm's available seeds. "
                        "Check training budgets and checkpoint coverage before interpreting differences.",
            "uncertainty": "Descriptive 95% percentile bootstrap over observed starts, 4000 resamples; "
                           "conditional on these policy seeds. Unavailable with <2 starts and unreliable "
                           "with few starts; does not quantify variability across independent training runs.",
            "offline": METHODS,
            "concordance": "Higher scores predict higher simulator progress (a proxy, not a quality label). "
                           "Same-group same-outcome pairs only. Missing score/progress and tied progress "
                           "excluded; ties use rel_tol=1e-10 and abs_tol=1e-12. "
                           "Group index = (concordant + 0.5 * score_only_tied) / comparable. Average groups "
                           "within each (start, arm, seed), then cells within start, then starts. Pair totals "
                           "describe coverage and are NOT independent observations.",
            "inspection": "Within each task/outcome select observed extremes, not absolute rarity labels. "
                          "Low/high integrated fixed-reference area per scored second indicates relatively "
                          "ordinary/unusual telemetry. Low mean speed flags low motion; see speed_metric for the stream. "
                          "An unusual success is a candidate for video inspection, not a verified recovery.",
            "interpretation": "Quality changes do not imply task success. A success effect requires the "
                              "independent held-out binary endpoint; this pilot is not definitive evidence.",
        },
        "figures": ["heldout_success.png", "offline_concordance.png"],
    }
    directory = root / "analysis"
    directory.mkdir(exist_ok=True)
    _figures(directory, summary)
    summary["figures"].extend(_quality_and_examples(root, directory, scored, summary["inspection_proxies"]))
    (directory / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Experiment directory containing completed group manifests")
    args = parser.parse_args(argv)
    analyze(args.root)
    print(f"Wrote {args.root / 'analysis' / 'summary.json'} and pilot figures")


if __name__ == "__main__":
    main()
