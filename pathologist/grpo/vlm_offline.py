"""Compare offline Qwen event evidence with ECOD/s on saved LIBERO trajectories.

No rollouts, training or remote inference. Uses the original VLTesting local
scanner. Episode caches and model files are stored under the output directory.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import tarfile
import time

import numpy as np

from .metric_profile import REDUCED_LIBERO_METRICS
from .reward import Trajectory, score_group


SOURCE = "64e00cc"
MODEL = "Qwen/Qwen3-VL-8B-Instruct"
REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
PROBE_MODEL = "Qwen/Qwen3.5-4B"
PROBE_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
FPS = 4
CLIP_STARTS = (0, 1, 2)
CLIP_DURATION = 2
LAST_CLIP_FRAME_SEC = CLIP_STARTS[-1] + CLIP_DURATION - 1 / FPS
TARGETS = {"4": "in the top drawer of the wooden cabinet", "7": "on the stove", "9": "on top of the wooden cabinet"}
PROMPT = (
    "This video shows a single robot arm from one front camera. The target is the black bowl that "
    "started {target}, not the plate or other objects. During this clip, does the arm carry "
    "the bowl away from where it was resting, with the bowl visibly moving together with the gripper? "
    "Do not count approaching, a stationary hold, an empty gripper, or merely bumping the bowl. "
    "If the gripper or bowl is obscured and you cannot tell, answer Unknown. "
    "Start your answer with exactly Yes, No, or Unknown."
)
PROTOCOL = dict(source_commit=SOURCE, model=MODEL, model_revision=REVISION, prompt=PROMPT,
                targets=TARGETS,
                clip_start_seconds=list(CLIP_STARTS), clip_duration_seconds=CLIP_DURATION,
                clip_frame_rate=FPS, yes_no_mass_min=.10, yes_min=.80, no_max=.20,
                cache_schema=1)


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load_telemetry(path):
    meta = read(path / "episode.json")
    with np.load(path / "trajectory.npz", allow_pickle=False) as z:
        t = z["timestamps"]
        ep = Trajectory(t, {k: z["metric__" + k] for k in REDUCED_LIBERO_METRICS}, int(z["success"]))
        raw_t = z["raw__timestamp_sec"]
        bowl = z["raw__" + meta["target_bowl"] + "_pos"]
        plate = z["raw__" + meta["target_plate"] + "_pos"]
        gripper = z["raw__robot0_eef_pos"]
        assert t[-1] >= 4 - 1e-8 and meta["success"] == bool(ep.success)
        i = int(np.argmin(abs(raw_t - 4)))
        # A diagnostic proxy, not a human transport label or a reward:
        # object displacement while the hand is near the target.
        close = np.linalg.norm(gripper[:i+1] - bowl[:i+1], axis=1) < .10
        moved = np.linalg.norm(bowl[:i+1] - bowl[0], axis=1)
        first = np.flatnonzero(close & (moved >= .04) & (raw_t[:i+1] <= LAST_CLIP_FRAME_SEC + 1e-8))
        distance = np.linalg.norm(bowl - plate, axis=1)
        progress = {
            horizon: float(distance[0] - distance[np.argmin(abs(raw_t - horizon))])
            if raw_t[-1] >= horizon - 1e-8 else None
            for horizon in (LAST_CLIP_FRAME_SEC, 6.)
        }
        info = dict(success=ep.success, duration=float(raw_t[-1]), final_distance=float(np.linalg.norm(bowl[-1] - plate[-1])),
                    reach_at_4=float(np.linalg.norm(gripper[i] - bowl[i])),
                    close_object_displacement=float(np.max(moved[close], initial=0.0)),
                    early_movement_sec=float(raw_t[first[0]]) if first.size else None,
                    goal_progress=progress,
                    action_digest=hashlib.sha256(z["raw__command"].tobytes()).hexdigest())
    return ep, info


def classify_pair(a, b):
    if a["success"] != b["success"]:
        return "mixed", int(b["success"] > a["success"])
    if a["success"]:
        if abs(a["duration"] - b["duration"]) >= .5-1e-8:
            return "both_succeeded_faster", int(b["duration"] < a["duration"])
    elif abs(a["duration"] - b["duration"]) <= 1e-8 and abs(a["final_distance"] - b["final_distance"]) >= .02:
        return "both_failed_closer_finish", int(b["final_distance"] < a["final_distance"])
    return None


def select(study):
    seen = set()
    episodes, pairs = {}, []
    for root in sorted(study.glob("spatial_*/seed_*")):
        cfg = read(root / "config.json")
        for path in [root / "base_eval.json", *sorted(root.glob("*_all/eval_*.json"))]:
            by_start = defaultdict(list)
            for record in read(path)["episodes"]:
                by_start[record["init_state_id"]].append(record)
            for start, records in sorted(by_start.items()):
                a, b = sorted(records, key=lambda e: e["eval_slot"])
                if a["init_state_sha256"] != b["init_state_sha256"] or any(
                        e["task_id"] != cfg["task_index"] for e in records):
                    raise ValueError(f"{path}: comparison requires the same task and settled state")
                folders = [root/e["artifacts"] for e in (a, b)]
                data = [load_telemetry(d)[1] for d in folders]
                result = classify_pair(*data)
                key = (cfg["task_index"], start, *(e["action_digest"] for e in data))
                if result and key not in seen:
                    seen.add(key)
                    ids = [str(d.relative_to(study)) for d in folders]
                    pairs.append(dict(task=cfg["task_index"], start=start, kind=result[0], preferred=result[1], episodes=ids))
                    episodes.update(zip(ids, data))
    return dict(pairs=pairs, episodes=episodes)


def _slice(ep, start, end):
    mask = (ep.timestamps >= start - 1e-8) & (ep.timestamps <= end + 1e-8)
    return Trajectory(ep.timestamps[mask], {k:v[mask] for k,v in ep.metrics.items()}, ep.success)


def rarity(ep, ref):
    score, = score_group([ep], reference=ref, scale=1, rarity_measure="per_second")
    return score.area / (ep.timestamps[-1] - ep.timestamps[0])


def event_decision(p_yes, mass):
    valid = np.array(mass) >= PROTOCOL["yes_no_mass_min"]
    values = np.asarray(p_yes)
    yes = np.flatnonzero(valid & (values >= PROTOCOL["yes_min"]))
    if yes.size:
        return 1, int(yes[0])
    if np.all(valid & (values <= PROTOCOL["no_max"])):
        return 0, None
    return None, None


def build_scanner(directory, model, model_id=MODEL):
    directory.mkdir(parents=True, exist_ok=True)
    files = ("__init__.py", "abc_data.py", "mosaic.py", "yesno_scan.py")
    git = subprocess.Popen(["git", "archive", SOURCE, *(f"VL_implemenation/{f}" for f in files)], stdout=subprocess.PIPE)
    with git.stdout, tarfile.open(fileobj=git.stdout, mode="r|") as archive:
        archive.extractall(directory, filter="data")
    if git.wait():
        raise RuntimeError("Could not export the pinned VLTesting scorer")
    sys.path.insert(0, str(directory))
    import torch
    from VL_implemenation import yesno_scan as vl
    if torch.cuda.device_count() != 1 or torch.cuda.mem_get_info()[0] < 40 * 1024**3:
        raise RuntimeError("Expose just one GPU with at least 40 GiB free")
    torch.cuda.set_per_process_memory_fraction(.35)
    torch.set_num_threads(2)

    class NonThinkingScanner(vl.QwenYesNoScanner):
        def set_prompt(self, prompt):
            # Qwen3.5 renders a closed, empty think block in direct-answer mode.
            # Do not score the next token inside an open reasoning block.
            self.prompt = prompt
            self.prompt_text = self.processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            if not self.prompt_text.endswith("<think>\n\n</think>\n\n"):
                raise RuntimeError("Expected Qwen3.5 direct-answer chat template")
            if hasattr(self, "runtime"):
                self.runtime["chat_template"] = self.prompt_text

    scanner_type = NonThinkingScanner if model_id == PROBE_MODEL else vl.QwenYesNoScanner
    scanner = scanner_type(model_path=model, model_id=model_id, prompt=PROMPT.format(target=TARGETS["4"]), frame_rate=FPS,
                           window_frames=FPS*CLIP_DURATION, batch_size=3, queue_depth=1,
                           use_surface_form_tokens=True, compile_model=False)
    return scanner, vl


def infer(folder, scanner, vl):
    start = time.perf_counter()
    with np.load(folder / "frames.npz", allow_pickle=False) as z:
        indices = np.rint(np.arange(4*FPS) / FPS * 20).astype(int)
        # Saved image axes are inverted relative to the policy's upright view.
        frames = np.ascontiguousarray(z["agentview_image"][indices, ::-1, ::-1])
    times = indices / 20
    windows = []
    for s in CLIP_STARTS:
        ii = tuple(range(s*FPS, (s+CLIP_DURATION)*FPS))
        windows.append(vl.Window(ii, float(times[ii[0]]), float(times[ii[-1]]), float(np.mean(times[list(ii)]))))
    load_sec = time.perf_counter() - start
    scores = scanner.score(vl.LoadedEpisode(None, frames, times, windows, load_sec), top_token_limit=0)
    decision, positive = event_decision(scores.p_yes, scores.yes_no_mass)
    eligible = scores.margin[scores.yes_no_mass >= PROTOCOL["yes_no_mass_min"]]
    return dict(p_yes=scores.p_yes.tolist(), margin=scores.margin.tolist(), yes_no_mass=scores.yes_no_mass.tolist(),
                event=decision, first_positive_clip=positive, max_eligible_margin=float(np.max(eligible)) if len(eligible) else None,
                frame_load_sec=load_sec, inference_wall_sec=scores.wall_sec, gpu_sec=scores.gpu_sec)


def _compare(x, y):
    return None if x is None or y is None or x == y or abs(x-y) <= 1e-8 else int(y > x)


def comparisons(a, b):
    event = _compare(a["event"], b["event"])
    hybrid = event
    if a["event"] == b["event"] == 1 and a["phase_rarity"] is not None and b["phase_rarity"] is not None:
        hybrid = _compare(-a["phase_rarity"], -b["phase_rarity"])
    return dict(ecod_full=_compare(-a["ecod_full"], -b["ecod_full"]),
                ecod_first_4s=_compare(-a["ecod_first_4s"], -b["ecod_first_4s"]),
                qwen_margin=_compare(a["max_eligible_margin"], b["max_eligible_margin"]),
                qwen_event=event, qwen_then_stage_ecod=hybrid,
                simulator_reach_at_4s=_compare(-a["reach_at_4"], -b["reach_at_4"]),
                simulator_near_bowl_displacement=_compare(a["close_object_displacement"], b["close_object_displacement"]))


def diagnostic_comparisons(rows, episodes):
    results = {}
    for label, inputs in (("pair_pooled_full_ecod", episodes),
                          ("pair_pooled_first_4s_ecod", [_slice(e, 0, 4) for e in episodes])):
        scores = score_group(inputs, scale=1, rarity_measure="per_second")
        # Quality is monotone in ECOD/s, but compare the actual rate to keep
        # the same tie tolerance as the fixed-reference comparison.
        results[label] = _compare(*(-s.area / (e.timestamps[-1] - e.timestamps[0])
                                    for s, e in zip(scores, inputs)))
    results["simulator_earlier_4cm_near_bowl"] = _compare(*(
        -r["early_movement_sec"] if r["early_movement_sec"] is not None else -np.inf for r in rows))
    for horizon in (LAST_CLIP_FRAME_SEC, 6.):
        results[f"simulator_goal_progress_at_{horizon:g}s"] = _compare(*(r["goal_progress"][horizon] for r in rows))
    return results


def summarize(spec, scored, telemetry):
    results = defaultdict(lambda: defaultdict(Counter))
    for p in spec["pairs"]:
        rows = [scored[i] for i in p["episodes"]]
        winners = comparisons(*rows)
        winners.update(diagnostic_comparisons(rows, [telemetry[i] for i in p["episodes"]]))
        for metric, winner in winners.items():
            status = "abstained_or_tied" if winner is None else "correct" if winner == p["preferred"] else "incorrect"
            for key in (p["kind"], f"{p['kind']}:task_{p['task']}"):
                results[key][metric][status] += 1
    return results


def run(study, out, model, model_id=MODEL):
    protocol = PROTOCOL if model_id == MODEL else dict(PROTOCOL, model=PROBE_MODEL, model_revision=PROBE_REVISION,
                                                        chat_mode="non_thinking")
    expected_type = "qwen3_5" if model_id == PROBE_MODEL else "qwen3_vl"
    if read(model/"config.json")["model_type"] != expected_type:
        raise ValueError(f"{model} does not contain the expected {model_id} architecture")
    if (out/"protocol.json").is_file() and read(out/"protocol.json") != protocol:
        raise ValueError("Frozen experiment protocol differs; choose another output directory")
    write(out/"protocol.json", protocol)
    spec = select(study)
    write(out/"pairs.json", spec)
    print("Selected unique pairs:", dict(Counter(p["kind"] for p in spec["pairs"])), flush=True)
    refs = {t: [load_telemetry(study / f"spatial_{t}/seed_37/ecod_rate_rank_all/train/group000/rollouts/{i}")[0]
                for i in range(6)] for t in (4,7,9)}
    # Independent first training group; approximate transport-conditioned
    # reference is selected from simulator geometry, never from test outcomes.
    phase_refs = {}
    for t, rr in refs.items():
        clips = []
        for i, ep in enumerate(rr):
            folder = study / f"spatial_{t}/seed_37/ecod_rate_rank_all/train/group000/rollouts/{i}"
            meta = read(folder/"episode.json")
            with np.load(folder/"trajectory.npz", allow_pickle=False) as z:
                ts, bowl, hand = z["raw__timestamp_sec"], z["raw__"+meta["target_bowl"]+"_pos"], z["raw__robot0_eef_pos"]
                for s in CLIP_STARTS:
                    idx = (ts >= s-1e-8) & (ts <= s+1.75+1e-8)
                    near = np.linalg.norm(hand[idx] - bowl[idx], axis=1) < .10
                    if np.sum(near) >= 3 and np.ptp(bowl[idx][near], axis=0).max() >= .04:
                        clips.append(_slice(ep,s,s+1.75))
        phase_refs[t] = clips
    scanner = None
    startup_sec = None
    scored = {}
    telemetry = {}
    for i, (name, info) in enumerate(spec["episodes"].items(), 1):
        marker = out / "scores" / (hashlib.sha256(name.encode()).hexdigest() + ".json")
        ep, _ = load_telemetry(study/name)
        telemetry[name] = ep
        task = int(Path(name).parts[0].removeprefix("spatial_"))
        if marker.is_file():
            scores = read(marker)
            if scores["archive"] != name or scores["action_digest"] != info["action_digest"]:
                raise ValueError(f"Stale scores for {name}")
        else:
            if scanner is None:
                started = time.perf_counter()
                scanner, vl = build_scanner(out/"rollouts/runtime/source", model, model_id)
                startup_sec = time.perf_counter() - started
                write(out/"runtime.json", scanner.runtime)
            prompt = PROMPT.format(target=TARGETS[str(task)])
            if scanner.prompt != prompt:
                scanner.set_prompt(prompt)
            scores = dict(archive=name, action_digest=info["action_digest"], **infer(study/name, scanner, vl))
            write(marker, scores)
        part = scores["first_positive_clip"]
        stage = CLIP_STARTS[part] if part is not None and phase_refs[task] else None
        scored[name] = dict(**info, **{k:v for k,v in scores.items() if k != "action_digest"},
                            ecod_full=rarity(ep, refs[task]), ecod_first_4s=rarity(_slice(ep,0,4), [_slice(e,0,4) for e in refs[task]]),
                            phase_rarity=rarity(_slice(ep,stage,stage+1.75), phase_refs[task]) if stage is not None else None)
        if i == 1 or i % 25 == 0:
            print(f"Scored {i}/{len(spec['episodes'])} saved episodes", flush=True)
    timings = {k: dict(total=float(np.sum([x[k] for x in scored.values()])),
                       median=float(np.median([x[k] for x in scored.values()])),
                       p95=float(np.quantile([x[k] for x in scored.values()], .95)))
               for k in ("frame_load_sec","inference_wall_sec","gpu_sec")}
    by_task = defaultdict(Counter)
    for name, row in scored.items():
        task = Path(name).parts[0]
        proxy = int(row["early_movement_sec"] is not None)
        by_task[task][f'proxy_{proxy}_qwen_{row["event"]}'] += 1
    prior = read(out/"summary.json") if (out/"summary.json").is_file() else {}
    resources = dict(model_startup_sec=startup_sec,
                     peak_gpu_reserved_mib=round(scanner.torch.cuda.max_memory_reserved()/1024**2) if scanner else None,
                     peak_host_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024) if scanner else None)
    if scanner is None and prior.get("episodes") == len(scored):
        resources = {k: prior.get(k) for k in resources}
    summary = dict(model=model_id, model_revision=protocol["model_revision"],
                   pair_comparisons=summarize(spec, scored, telemetry),
                   episodes=len(scored), windows=len(scored)*len(CLIP_STARTS),
                   event_decisions=Counter(str(x["event"]) for x in scored.values()),
                   motion_proxy_cross_tab=by_task,
                   phase_reference_counts={k:len(v) for k,v in phase_refs.items()}, timing_seconds_per_episode=timings,
                   pair_definitions="Equal-length failures: lower final 3D bowl–plate distance, gap ≥2 cm. Successful: faster by ≥0.5 s. Mixed: simulator success. These are comparison targets, not human transport annotations.",
                   diagnostic_definition="Goal progress is reduced bowl–plate distance at a fixed time, missing for trajectories that already ended. It shares a geometric quantity with the failure comparison target. Early movement is the first 4 cm displacement when the gripper is within 10 cm of the bowl, through the last VLM frame.")
    summary.update(resources)
    write(out/"episode_scores.json", scored)
    write(out/"summary.json", summary)
    print(json.dumps({k:v for k,v in summary.items() if k != "pair_comparisons"}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--model-id", default=MODEL, choices=(MODEL, PROBE_MODEL))
    args = p.parse_args()
    run(args.study, args.output, args.model, args.model_id)


if __name__ == "__main__":
    main()
