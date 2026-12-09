"""Reconstruct and plot the actual ECOD integrand from archived keep-all groups."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from .experiment import load_episode, read_json
from .reward import score_group


def reconstruct(folder):
    log = read_json(folder / "group.json")
    if (log["arm"], log["phase"], log["rarity_measure"], log["bonus_mode"]) != (
            "ecod_rate_rank_all", "train", "per_second", "rank"):
        raise ValueError(f"{folder}: expected a keep-all ECOD/s training group")
    records = sorted(log["episodes"], key=lambda e: e["rollout"])
    if (len(records) != 6 or [r["rollout"] for r in records] != list(range(6))
            or len({r["init_state_sha256"] for r in records}) != 1):
        raise ValueError(f"{folder}: expected six trajectories from the same settled start")
    episodes = [load_episode(folder / "rollouts" / str(r["rollout"]), log["metric_profile"]) for r in records]
    scores = score_group(episodes, rarity_measure="per_second", bonus_mode="rank", scale=log["scale"],
                         bonus_weight=log["lamb"], return_curves=True)
    lines = []
    for r, ep, s in zip(records, episodes, scores):
        t, y = ep.timestamps, s.curve
        area = float(np.sum(np.diff(t) * (.5 * (y[1:] + y[:-1]))))
        mean = area / (t[-1] - t[0])
        if (ep.success != r["success"] or sorted(ep.metrics) != log["reward_metrics"]
                or not math.isclose(mean, r["rarity_per_second"], rel_tol=1e-12)
                or not math.isclose(area, r["area"], rel_tol=1e-12)
                or r["rank_in_outcome"] != s.rank_in_outcome or r["reward"] != s.reward):
            raise ValueError(f"{folder}: reconstructed curve doesn't match rollout {r['rollout']}")
        lines.append(dict(slot=r["rollout"], success=bool(ep.success), mean=mean, rank=s.rank_in_outcome,
                          reward=s.reward, seconds=t.tolist(), score=y.tolist()))
    return dict(task=records[0]["task_id"], instruction=records[0]["instruction"], group=log["group_index"],
                start=log["init_id"], policy_step=log["policy_step"], episodes=lines)


def plot(groups, path, seed, xmax, ymax):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator
    fig = Figure(figsize=(11.6, 8.15), facecolor="white")
    FigureCanvasAgg(fig)
    axs = fig.subplots(7, 2, sharex=True, sharey=True, gridspec_kw={"height_ratios": [1.85] + [1]*6})
    fig.subplots_adjust(left=.073, right=.987, top=.842, bottom=.08, wspace=.105, hspace=.40)
    colors = {True: "#19796f", False: "#af4925"}
    for col, g in enumerate(groups):
        top = axs[0, col]
        n = len(g["episodes"])
        top.set_title(f"Group {g['group']:03d}  ·  start {g['start']}  ·  {sum(e['success'] for e in g['episodes'])}/{n} succeeded",
                      loc="left", fontsize=11, fontweight="bold", pad=5)
        for i, e in enumerate(g["episodes"], 1):
            ax = axs[i, col]
            t, v, ok = e["seconds"], e["score"], e["success"]
            color = colors[ok]
            top.plot(t, v, color=color, lw=.7, alpha=.62)
            ax.plot(t, v, color=color, lw=.9)
            ax.plot(t[-1], v[-1], marker="o" if ok else "x", color=color, ms=4)
            ax.hlines(e["mean"], t[0], t[-1], colors="#434849", lw=.65, linestyles="dashed")
            ax.set_title(f"Slot {e['slot']}  ·  {'success' if ok else 'failure'}  ·  ECOD/s {e['mean']:.2f}"
                         f"  ·  rank {e['rank']}", loc="left", fontsize=8.5, pad=.5)
    for ax in axs.flat:
        ax.set(xlim=(0, xmax), ylim=(0, ymax))
        ax.grid(axis="x", color="#e2e5e5", lw=.6)
        ax.spines[["top", "right"]].set_visible(False)
        for name in ("left", "bottom"):
            ax.spines[name].set_color("#c2c8c8")
        ax.tick_params(labelsize=8, length=2, color="#a6aaaa")
        ax.xaxis.set_major_locator(MultipleLocator(2))
        ax.set_yticks([0, 10, 20] if ymax < 30 else [0, 15, 30])
    task = groups[0]["task"]
    title = {4: "Top drawer", 7: "Stove", 9: "Cabinet-top"}.get(task, f"Task {task}")
    fig.text(.073, .969, f"{title}  |  Pooled ECOD score through time", fontsize=17, weight="bold")
    fig.text(.073, .937, f"LIBERO Spatial {task}  ·  training seed {seed}  ·  six attempts per group"
             "  ·  raw 20 Hz scores, no smoothing or padding", fontsize=10)
    legend = [Line2D([], [], color=colors[k], marker="o" if k else "x", label="Success" if k else "Failure") for k in (True, False)]
    legend.append(Line2D([], [], color="#434849", ls="--", label="Time-average score (ECOD/s)"))
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.066, .923), ncol=3, frameon=False, fontsize=9)
    fig.text(.014, .47, "Instantaneous aggregate ECOD score", rotation=90, ha="center", va="center", fontsize=11)
    fig.text(.52, .022, "Time since settled start (seconds)", ha="center", fontsize=11)
    fig.savefig(path, dpi=155)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("--seed", type=int, default=37)
    p.add_argument("--groups", type=int, nargs=2, default=[0, 1])
    p.add_argument("--output", type=Path)
    a = p.parse_args(argv)
    tasks = read_json(a.study / "screen/selection.json")["task_indices"]
    if len(set(a.groups)) != 2:
        p.error("choose two different group indices")
    groups = [reconstruct(a.study / f"spatial_{k}/seed_{a.seed}/ecod_rate_rank_all/train/group{i:03d}")
              for k in tasks for i in a.groups]
    episodes = [e for g in groups for e in g["episodes"]]
    xmax = math.ceil(max(e["seconds"][-1] for e in episodes) - 1e-9)
    ymax = 5 * math.ceil(max(max(e["score"]) for e in episodes) / 5)
    out = a.output or a.study / "analysis" / "score_curves"
    out.mkdir(parents=True, exist_ok=True)
    for k in tasks:
        plot([g for g in groups if g["task"] == k], out / f"spatial_{k}.png", a.seed, xmax, ymax)
    (out / "curves.json").write_text(json.dumps(dict(seed=a.seed, groups=groups), separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
