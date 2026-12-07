"""Tables and figures from train_eval.py (and optionally active_learning.py) outputs.

Example::

    python -m world_model_expt.analyze --runs-dir wm_runs --al-dir wm_al --out-dir wm_report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from world_model_expt.data import MODALITIES

TYPE_ORDER = ["pick", "place", "insert", "remove", "none"]
COLORS = {"vision": "#4C78A8", "proprio": "#F58518", "ft": "#54A24B"}
LABELS = {"vision": "vision", "proprio": "proprioception", "ft": "force/torque"}


def add_relative(df: pd.DataFrame) -> pd.DataFrame:
    """Scale each modality's error/disagreement by its own mean over all test steps."""
    df = df.copy()
    for m in MODALITIES:
        df[f"rel_err_{m}"] = df[f"err_{m}"] / df[f"err_{m}"].mean()
        df[f"rel_dis_{m}"] = df[f"dis_{m}"] / df[f"dis_{m}"].mean()
    return df


def by_type(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    cols = [f"{prefix}_{m}" for m in MODALITIES]
    table = df.groupby("high_type")[cols].mean()
    table["steps"] = df.groupby("high_type").size()
    return table.reindex([t for t in TYPE_ORDER if t in table.index]).round(3)


def bar_by_type(table: pd.DataFrame, prefix: str, title: str, path: Path) -> None:
    types = list(table.index)
    x = np.arange(len(types))
    width = 0.26
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for k, m in enumerate(MODALITIES):
        ax.bar(x + (k - 1) * width, table[f"{prefix}_{m}"], width, label=LABELS[m], color=COLORS[m])
    ax.axhline(1.0, color="#888", lw=0.8, ls="--")
    ax.set_xticks(x, types)
    ax.set_ylabel("relative to modality's test mean")
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def dilution_plot(frames: dict[str, pd.DataFrame], path: Path) -> pd.DataFrame:
    rows = []
    for cfg, df in frames.items():
        for t in TYPE_ORDER:
            sub = df[df.high_type == t]
            if len(sub):
                rows.append({"config": cfg, "high_type": t, **{m: sub[f"err_{m}"].mean() for m in MODALITIES}})
    table = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=False)
    for ax, m in zip(axes, MODALITIES):
        pivot = table.pivot(index="high_type", columns="config", values=m).reindex(
            [t for t in TYPE_ORDER if t in set(table.high_type)])
        pivot.plot.bar(ax=ax, rot=0, width=0.8, legend=(m == "ft"))
        ax.set_title(f"{LABELS[m]} prediction error", fontsize=10)
        ax.set_xlabel("")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("MSE (normalized units)")
    if axes[2].get_legend():
        axes[2].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return table.round(4)


def timeline(df: pd.DataFrame, path: Path) -> str:
    contact = df[df.high_type.isin(["insert", "remove"])].groupby("file").size()
    file = contact.idxmax() if len(contact) else df.file.iloc[0]
    sub = df[df.file == file].sort_values("t")
    fig, ax = plt.subplots(figsize=(10, 3.4))
    shade = {"pick": "#eeeeee", "place": "#dddddd", "insert": "#f6d6d6", "remove": "#d6e4f6"}
    for t_type, color in shade.items():
        for _, run in sub[sub.high_type == t_type].groupby("episode_id"):
            ax.axvspan(run.t.min(), run.t.max(), color=color, lw=0)
    for m in MODALITIES:
        y = sub[f"rel_err_{m}"].rolling(5, center=True, min_periods=1).mean()
        ax.plot(sub.t, y, color=COLORS[m], lw=1.2, label=LABELS[m])
    ax.set_yscale("log")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("relative error (log)")
    ax.set_title(f"{file}: shading = pick / place / insert (red) / remove (blue)", fontsize=9)
    ax.legend(frameon=False, fontsize=8, ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return str(file)


def ablation_table(path: Path) -> pd.DataFrame:
    ab = pd.read_csv(path)
    base = ab[ab.dropped_input == "none"].set_index("predicted")["err"]
    ab["ratio_vs_full_input"] = ab.apply(lambda r: r.err / base[r.predicted], axis=1)
    return ab.pivot(index="dropped_input", columns="predicted", values="ratio_vs_full_input").round(2)


def al_plot(al: pd.DataFrame, path: Path) -> pd.DataFrame:
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, m in zip(axes, MODALITIES):
        for strategy, style in (("random", "--"), ("disagreement", "-")):
            g = al[al.strategy == strategy].groupby("n_episodes")[f"err_{m}_contact"]
            mean, std = g.mean(), g.std().fillna(0)
            ax.plot(mean.index, mean.values, style, color=COLORS[m], label=strategy)
            ax.fill_between(mean.index, mean - std, mean + std, color=COLORS[m], alpha=0.12)
        ax.set_title(f"{LABELS[m]} error on insert/remove", fontsize=9)
        ax.set_xlabel("training episodes")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=7)
    axes[0].set_ylabel("test MSE (normalized)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    last = al[al["round"] == al["round"].max()]
    return last.groupby("strategy")[[c for c in al.columns if c.startswith("err_")]].agg(["mean", "std"]).round(4)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", required=True, type=Path)
    p.add_argument("--al-dir", type=Path, default=None)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--main-config", default="balanced")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((args.runs_dir / "summary.json").read_text())
    frames = {c: add_relative(pd.read_csv(args.runs_dir / c / "steps.csv")) for c in summary["configs"]}
    main_df = frames[args.main_config]
    lines = ["# World-model probe on REASSEMBLE", "",
             f"Train recordings: {len(summary['train_files'])}, test recordings: {len(summary['test_files'])}, "
             f"history: {summary['history']} steps, input dims: {summary['dims']}.", ""]

    skill = pd.DataFrame({cfg: {LABELS[m]: 1 - v["test_err"][m] / v["copy_last_baseline_err"][m] for m in MODALITIES}
                          for cfg, v in summary["configs"].items()}).round(3)
    lines += ["Skill over a copy-the-last-observation baseline (1 - model MSE / baseline MSE; "
              "above 0 means the model predicts better than assuming nothing changes):", "", skill.to_markdown(), ""]
    err_t = by_type(main_df, "rel_err")
    dis_t = by_type(main_df, "rel_dis")
    bar_by_type(err_t, "rel_err", f"Per-modality prediction error by action ({args.main_config})", args.out_dir / "fig1_error_by_action.png")
    bar_by_type(dis_t, "rel_dis", f"Per-modality ensemble disagreement by action ({args.main_config})", args.out_dir / "fig2_disagreement_by_action.png")
    lines += ["## Q1. Where is the model unreliable, per modality?", "",
              "Relative error (1.0 = that modality's average over the test set):", "", err_t.to_markdown(), "",
              "Relative ensemble disagreement:", "", dis_t.to_markdown(), "",
              f"Spearman correlation between per-step error and disagreement: " +
              ", ".join(f"{LABELS[m]} {main_df[f'err_{m}'].corr(main_df[f'dis_{m}'], method='spearman'):.2f}" for m in MODALITIES),
              "", "![](fig1_error_by_action.png)", "", "![](fig2_disagreement_by_action.png)", ""]

    if "high_success" in main_df:
        fail = main_df[main_df.high_type.isin(["pick", "place", "insert", "remove"])]
        ft = fail.groupby("high_success")[[f"rel_err_{m}" for m in MODALITIES]].mean().round(3)
        lines += ["Relative error in failed (0) vs successful (1) high-level actions:", "", ft.to_markdown(), ""]

    tl_file = timeline(main_df, args.out_dir / "fig3_timeline.png")
    lines += [f"Timeline for test recording `{tl_file}`:", "", "![](fig3_timeline.png)", ""]

    if len(frames) > 1:
        dil = dilution_plot(frames, args.out_dir / "fig4_loss_weighting.png")
        lines += ["## Q2. Does the high-dimensional modality crowd out the others?", "",
                  "Absolute test MSE per head under each training configuration "
                  "(`concat` weights every dimension equally, so vision dominates; `balanced` weights each modality equally):",
                  "", dil.to_markdown(index=False), "", "![](fig4_loss_weighting.png)", ""]
    for cfg in frames:
        abl = args.runs_dir / cfg / "input_ablation.csv"
        if abl.exists():
            lines += [f"Input ablation ({cfg}): error ratio when one input modality is blanked "
                      "(rows = blanked input, columns = predicted modality):", "", ablation_table(abl).to_markdown(), ""]

    if args.al_dir and (args.al_dir / "active_learning.csv").exists():
        al = pd.read_csv(args.al_dir / "active_learning.csv")
        final = al_plot(al, args.out_dir / "fig5_active_learning.png")
        lines += ["## Q3. Does the model's disagreement pick more useful data?", "",
                  "Test error after the final round (mean, std over repeats):", "", final.to_markdown(), "",
                  "![](fig5_active_learning.png)", ""]
    (args.out_dir / "report.md").write_text("\n".join(lines))
    print(f"wrote {args.out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
