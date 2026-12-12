"""Reproducible, resumable online OpenVLA/LIBERO GRPO pilot.

Run ``python -m pathologist.grpo.experiment --help``. Calibrate first, then
launch the arms independently (one GPU each). The binary environment outcome
is always recorded and is the only success criterion at evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

import numpy as np
import torch

from .metric_profile import METRIC_PROFILES, select_metric_features
from .reward import Trajectory, score_group
from .training import Replay, group_advantages, update_group


RANK_ARM = "ecod_rate_rank"
RANK_ARMS = (RANK_ARM, "ecod_rate_rank_all")
DIRECT_RATE_ARM = "ecod_rate_only_all"
RANK_STEP = 0.1
RATE_ARMS = ("ecod_rate", "ecod_rate_all", *RANK_ARMS)
ARMS = ("binary", "ecod", "binary_all", "ecod_all", *RATE_ARMS)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def provenance(checkpoint, *, command=None):
    from .policy import MODEL_ID, MODEL_REVISION
    files = sorted(Path(__file__).parent.glob("*.py"))
    source = Path(os.environ.get("OPENVLA_SOURCE", Path(checkpoint).parent / "openvla"))
    rev = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"],
                         capture_output=True, text=True, check=False)
    return {
        "command": command or [sys.executable, "-m", "pathologist.grpo.experiment", *sys.argv[1:]],
        "sim_python": os.environ.get("GRPO_SIM_PYTHON", sys.executable),
        "checkpoint_origin": MODEL_ID, "intended_checkpoint_revision": MODEL_REVISION,
        "openvla_source_revision": rev.stdout.strip() if rev.returncode == 0 else None,
        "packages": {k: importlib.metadata.version(k) for k in ("torch", "transformers", "peft", "timm", "numpy")},
        "gpu": torch.cuda.get_device_name(), "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }


def group_seed(seed, phase_number, group_index):
    return int(np.random.SeedSequence([seed, phase_number, group_index]).generate_state(1)[0])


def schedule(cal_ids, train_ids, eval_ids, n_train, seed):
    splits = [list(ids) for ids in (cal_ids, train_ids, eval_ids)]
    if any(not ids or min(ids) < 0 or len(set(ids)) != len(ids) for ids in splits):
        raise ValueError("state ID splits must be nonempty and contain unique, nonnegative IDs")
    if any(set(splits[i]) & set(splits[j]) for i in range(3) for j in range(i)):
        raise ValueError("calibration, training and held-out initial states overlap")
    if n_train < 1:
        raise ValueError("training requires at least one group")
    result = {}
    for phase, ids, n, prefix in zip(("calibration", "train", "eval"), splits,
                                      [len(cal_ids), n_train, len(eval_ids)], [0, 1, 2]):
        # Seeds do not depend on reward arm, skipped updates, or episode duration.
        result[phase] = [(int(ids[i % len(ids)]), group_seed(seed, prefix, i))
                         for i in range(n)]
    return result


def load_episode(folder, metric_profile="full"):
    with np.load(folder / "trajectory.npz", allow_pickle=False) as data:
        metrics = {k[8:]: data[k] for k in data if k.startswith("metric__")}
        return Trajectory(data["timestamps"], select_metric_features(metrics, metric_profile), bool(data["raw__success"][-1]))


def load_replay(folder):
    with np.load(folder / "policy.npz", allow_pickle=False) as data, \
            np.load(folder / "frames.npz", allow_pickle=False) as frames:
        # Last image is terminal. Exact same rotation and raw pre-action pixels
        # as collection. Do not JPEG-decode/re-render a visualization as input.
        return Replay(frames["agentview_image"][:-1, ::-1, ::-1], data["tokens"], data["old_logps"])


def freeze_config(path, cfg):
    if path.exists():
        if read_json(path) != cfg:
            raise ValueError(f"{path}: parameters changed; choose another experiment root")
    else:
        write_json(path, cfg)


def rate_calibration(root, cfg, sched):
    """Freeze a median rate using only the original, disjoint calibration rollouts."""
    rates = []
    for i, (init, seed) in enumerate(sched["calibration"]):
        folder = root / "calibration" / f"group{i:03}"
        g = read_json(folder / "group.json")
        if (g["phase"], g["init_id"], g["seed"], len(g["episodes"])) != (
            "calibration", init, seed, cfg["group_size"]
        ):
            raise ValueError(f"{folder}: calibration group does not match the experiment")
        if (g["task"] != f"libero_spatial:{cfg['task_index']}"
                or g.get("metric_profile", "full") != cfg.get("metric_profile", "full")):
            raise ValueError(f"{folder}: calibration task or reward metric profile mismatch")
        for rec in g["episodes"]:
            with np.load(folder / "rollouts" / str(rec["rollout"]) / "trajectory.npz") as data:
                ts = data["timestamps"]
                if len(ts) < 2 or not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0):
                    raise ValueError(f"{folder}: missing or invalid scored time")
                rate = float(rec["area"] / (ts[-1] - ts[0]))
            if not np.isfinite(rate) or rate < 0:
                raise ValueError(f"{folder}: invalid calibration rarity per second")
            if rate > 0:
                rates.append(rate)
    if not rates:
        raise ValueError("calibration produced no positive rarity rates")
    result = dict(rarity_measure="per_second", scale=median(rates), positive_rates=rates,
                  init_ids=cfg["cal_ids"], denominator="last minus first scored simulator timestamp")
    freeze_config(root / "calibration" / "scale_per_second.json", result)
    return result["scale"]


def one_group(backend, folder, *, phase, arm, cfg, init_id, seed, index, step, scale):
    direct = arm == DIRECT_RATE_ARM
    weight = cfg["bonus_weight"] if arm.startswith("ecod") and not direct else 0
    ranked = arm in RANK_ARMS
    if ranked:
        weight = RANK_STEP * cfg["group_size"]
        if weight >= 1:
            raise ValueError("fixed 0.1 rank steps require fewer than 10 rollouts per group")
    header = dict(phase=phase, arm=arm, task=f"libero_spatial:{cfg['task_index']}",
                  init_id=init_id, seed=seed, policy_step=step, group_index=index,
                  lamb=weight, scale=scale)
    if "metric_profile" in cfg:
        header["metric_profile"] = cfg["metric_profile"]
    if ranked:
        header.update(bonus_mode="rank", rank_step=RANK_STEP)
    if direct:
        header["reward_mode"] = "negative_ecod_per_second"
    measure = ("per_second" if arm in RATE_ARMS or direct else
               cfg.get("control_rarity_measure", "area") if arm.startswith("binary") else "area")
    if measure == "per_second":
        header["rarity_measure"] = measure
    marker = folder / "group.json"
    if marker.exists():
        group = read_json(marker)
        if any(group[k] != v for k, v in header.items()):
            raise ValueError(f"refusing stale group {folder}")
        return group
    folder.mkdir(parents=True, exist_ok=True)
    print(f"{arm} {phase} group {index}: init={init_id}, updates={step}", flush=True)
    # Backend saves the exact observations/tokens/logp used for training, as
    # well as the metric series and simulator-derived progress (not a reward).
    records = backend.collect(folder, init_id, seed, cfg["horizon"], training=phase == "train")
    if len(records) != cfg["group_size"]:
        raise RuntimeError("incomplete rollout group")
    if any(r.get("task_id", cfg["task_index"]) != cfg["task_index"] for r in records):
        raise RuntimeError("collected simulator task does not match the requested task")
    trajectories = [load_episode(folder / "rollouts" / str(i), cfg.get("metric_profile", "full"))
                    for i in range(len(records))]
    if "metric_profile" in cfg:
        header["reward_metrics"] = sorted(trajectories[0].metrics)
    scores = score_group(trajectories, scale=scale, bonus_weight=weight, rarity_measure=measure,
                         bonus_mode="rank" if ranked else "continuous")
    for i, (rec, tr, score) in enumerate(zip(records, trajectories, scores)):
        span = float(tr.timestamps[-1] - tr.timestamps[0])
        rate = score.area / span
        rec.update(rollout=i, area=float(score.area), scored_duration_s=span, rarity_per_second=rate,
                   reward=-rate if direct else float(score.reward))
        if not direct:
            rec["quality"] = float(score.quality)
        if ranked:
            rec["rank_in_outcome"] = score.rank_in_outcome
    group = dict(**header, episodes=records)
    write_json(marker, group)
    print(f"{arm} {phase} group {index}: outcomes={[int(r['success']) for r in records]}", flush=True)
    return group


def train_groups(root, backend, arm, cfg, train_schedule, scale):
    """Yield (groups drawn, optimizer steps) at restore and every atomic checkpoint.

    The caller can finish evaluations at a boundary before allowing the next
    update. On restart the first yield revisits exactly that policy and budget.
    """
    dest = root / arm
    dest.mkdir(exist_ok=True)
    optimizer = torch.optim.AdamW(backend.parameters(), lr=cfg["lr"], weight_decay=0)
    ckpt = dest / "checkpoint.pt"
    target = cfg.get("mixed_group_target")
    if target is not None and (arm.endswith("_all") or not 1 <= target <= len(train_schedule)):
        raise ValueError("mixed_group_target requires a mixed-only arm and cannot exceed attempted groups")
    next_group = step = 0
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        backend.restore(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        next_group, step = state["next_group"], state["policy_step"]
        del state
    yield next_group, step
    for i in range(next_group, len(train_schedule)):
        # With one accepted group per update batch, homogeneous draws consume
        # rollout budget but do not consume an update. This also holds on resume.
        if target is not None and step // cfg["epochs"] >= target:
            break
        init_id, seed = train_schedule[i]
        folder = dest / "train" / f"group{i:03}"
        group = one_group(backend, folder, phase="train", arm=arm, cfg=cfg, init_id=init_id,
                          seed=seed, index=i, step=step, scale=scale)
        records = group["episodes"]
        adv, reason = group_advantages([r["reward"] for r in records], [r["success"] for r in records],
                                       mixed_only=not arm.endswith("_all"))
        stats = []
        if adv is not None:
            memories = [load_replay(folder / "rollouts" / str(j)) for j in range(len(records))]
            stats = update_group(memories, adv, backend.log_prob, optimizer,
                                 rng=np.random.default_rng(seed), batch_size=cfg["microbatch"],
                                 steps_per_episode=cfg["steps_per_episode"], epochs=cfg["epochs"])
            del memories
            step += len(stats)
        write_json(folder / "update.json", dict(skipped=reason, epochs=stats, policy_step=step,
                                               advantages=None if adv is None else adv.tolist()))
        # A crash before replace() replays this group against the pre-update
        # checkpoint and identical minibatch seed. A crash afterwards skips it.
        tmp = ckpt.with_suffix(".tmp")
        next_group = i + 1
        torch.save(dict(next_group=next_group, policy_step=step, weights=backend.snapshot(),
                        optimizer=optimizer.state_dict()), tmp)
        os.replace(tmp, ckpt)
        print(f"{arm} group {i}: optimizer_steps={step}, skip={reason}", flush=True)
        yield next_group, step


def train_arm(root, backend, arm, cfg, sched, scale):
    dest = root / arm
    for next_group, step in train_groups(root, backend, arm, cfg, sched["train"], scale):
        pass  # The pilot evaluates only its endpoint.
    outcomes = []
    for i, (init_id, seed) in enumerate(sched["eval"]):
        g = one_group(backend, dest / "eval" / f"group{i:03}", phase="eval", arm=arm, cfg=cfg,
                      init_id=init_id, seed=seed, index=i, step=step, scale=scale)
        outcomes.extend(int(e["success"]) for e in g["episodes"])
    result = dict(held_out_successes=sum(outcomes), held_out_episodes=len(outcomes),
                  optimizer_steps=step, train_rollouts=next_group*cfg["group_size"])
    target = cfg.get("mixed_group_target")
    if target is not None:
        accepted = step // cfg["epochs"]
        result.update(mixed_group_target=target, accepted_mixed_groups=accepted, target_reached=accepted == target)
    write_json(dest / "result.json", result)


def parse_ids(spec):
    try:
        return [int(s) for s in spec.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integer initial-state IDs") from exc


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("calibration", *ARMS))
    p.add_argument("root", type=Path)
    p.add_argument("--checkpoint", required=True, help="Local HF OpenVLA LIBERO-Spatial checkpoint directory")
    p.add_argument("--task-index", type=int, choices=range(10), default=0, help="LIBERO-Spatial task index")
    p.add_argument("--metric-profile", choices=METRIC_PROFILES,
                   help="New runs default to four original motion metrics. Existing runs retain their frozen profile.")
    p.add_argument("--cal-ids", type=parse_ids, default=[40, 41])
    p.add_argument("--train-ids", type=parse_ids, default=list(range(8)))
    p.add_argument("--eval-ids", type=parse_ids, default=list(range(20, 28)))
    p.add_argument("--train-groups", type=int, default=8)
    p.add_argument("--mixed-group-target", type=int,
                   help="Resample until this many mixed groups have trained or --train-groups attempts are exhausted")
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--horizon", type=int, default=220)
    p.add_argument("--temperature", type=float, default=1.2)
    p.add_argument("--bonus-weight", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--microbatch", type=int, default=4)
    p.add_argument("--steps-per-episode", type=int, default=16)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--seed", type=int, default=37)
    args = p.parse_args(argv)
    if args.phase in RANK_ARMS and args.group_size * RANK_STEP >= 1:
        p.error("fixed 0.1 rank increments require --group-size < 10 to keep the success/failure gap")
    cfg = {k: v for k, v in vars(args).items() if k not in ("phase", "root")}
    cfg["checkpoint"] = str(Path(cfg["checkpoint"]).expanduser().resolve(strict=True))
    frozen_path = args.root / "config.json"
    frozen = read_json(frozen_path) if frozen_path.exists() else {}
    if cfg["metric_profile"] is None:
        cfg["metric_profile"] = frozen.get("metric_profile", "full" if frozen else "reduced")
    if frozen and "metric_profile" not in frozen and cfg["metric_profile"] == "full":
        del cfg["metric_profile"]
    if cfg["mixed_group_target"] is None:
        cfg.pop("mixed_group_target")
    elif args.phase.endswith("_all") or not 1 <= args.mixed_group_target <= args.train_groups:
        p.error("--mixed-group-target requires mixed-only training and must be between 1 and --train-groups")
    if not (0 < cfg["bonus_weight"] < 1 and cfg["group_size"] >= 2 and cfg["horizon"] > 4
            and cfg["epochs"] >= 1 and cfg["lr"] > 0 and cfg["temperature"] > 0):
        p.error("invalid bonus weight, group size, horizon, learning rate, or temperature")
    sched = schedule(cfg["cal_ids"], cfg["train_ids"], cfg["eval_ids"], cfg["train_groups"], cfg["seed"])
    root = args.root
    freeze_config(root / "config.json", cfg)
    calibration = root / "calibration" / "scale.json"
    if args.phase != "calibration" and not calibration.exists():
        p.error("complete the independent calibration phase first")
    if args.phase == "calibration" and calibration.exists():
        print(f"Calibration already complete: {calibration}")
        return
    from .backend import Backend
    with Backend(cfg) as backend:
        write_json(root / args.phase / "provenance.json", {
            **provenance(cfg["checkpoint"]), "simulator": backend.workers.provenance,
        })
        if args.phase == "calibration":
            areas = []
            for i, (init, seed) in enumerate(sched["calibration"]):
                group = one_group(backend, root / "calibration" / f"group{i:03}", phase="calibration",
                                  arm="calibration", cfg=cfg, init_id=init, seed=seed,
                                  index=i, step=0, scale=1.0)
                areas.extend(r["area"] for r in group["episodes"] if r["area"] > 0)
            if not areas:
                raise ValueError("calibration produced no positive ECOD areas")
            write_json(calibration, dict(scale=median(areas), positive_areas=areas))
        else:
            scale = rate_calibration(root, cfg, sched) if args.phase in RATE_ARMS else read_json(calibration)["scale"]
            train_arm(root, backend, args.phase, cfg, sched, scale)


if __name__ == "__main__":
    main()
