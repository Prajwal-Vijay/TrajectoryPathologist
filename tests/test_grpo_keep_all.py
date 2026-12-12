from concurrent.futures import ThreadPoolExecutor
import hashlib
import random
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from pathologist.grpo import direct_rate_report, keep_all
from pathologist.grpo.experiment import read_json
from pathologist.grpo.metric_profile import REDUCED_LIBERO_METRICS


@pytest.fixture
def runner(monkeypatch, tmp_path):
    """CPU policy with real GRPO, scoring, replay archives and checkpoint IO."""
    events, instances = [], []
    model = tmp_path / "model"
    model.mkdir()

    class Backend:
        fail_once = None

        def __init__(self, cfg):
            self.cfg = cfg
            self.param = torch.nn.Parameter(torch.tensor(0.0))
            self.workers = SimpleNamespace(provenance={"task_id": cfg["task_index"]})
            self.id = len(instances)
            self.train_rng = []
            instances.append(self)
            random.seed(cfg["seed"])
            np.random.seed(cfg["seed"])
            torch.manual_seed(cfg["seed"])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def parameters(self):
            return [self.param]

        def snapshot(self):
            return {"param": self.param.detach().clone()}

        def restore(self, state):
            with torch.no_grad():
                self.param.copy_(state["param"])

        def log_prob(self, frames, tokens):
            sign = 2 * torch.as_tensor(tokens) - 1
            return -torch.nn.functional.softplus(self.param * -sign)

        def _record(self, init, seed, slot, success):
            sha = hashlib.sha256(str(init).encode()).hexdigest()
            return dict(init_state_id=init, init_state_sha256=sha, task_id=self.cfg["task_index"],
                        group_seed=seed, rng_slot=slot, success=success)

        def collect(self, folder, init_id, seed, horizon, *, training):
            assert training and horizon == 220
            events.append(("train", folder, self.param.item()))
            self.train_rng.append((random.random(), np.random.random(), torch.rand(()).item()))
            episodes = []
            for slot in range(self.cfg["group_size"]):
                dest = folder / "rollouts" / str(slot)
                dest.mkdir(parents=True, exist_ok=True)
                y = init_id == 1 or (init_id >= 3 and slot >= 3)
                # First two homogeneous groups have varying rates; group 2
                # has identical rates and outcomes. All three cost six draws.
                vals = np.arange(4) + (0 if init_id == 2 else slot * 5)
                np.savez(dest / "trajectory.npz", timestamps=[0, 1, 2, 3], raw__success=[0, 0, 0, y],
                         **{"metric__" + k: vals for k in (*REDUCED_LIBERO_METRICS, "visual_flow")})
                np.savez(dest / "frames.npz", agentview_image=np.zeros((5, 2, 2, 3), np.uint8))
                tok = np.full((4, 1), slot >= 3, dtype=int)
                np.savez(dest / "policy.npz", tokens=tok, old_logps=self.log_prob([], tok).detach().numpy())
                episodes.append(self._record(init_id, seed, slot, y))
            return episodes

        def collect_starts(self, folder, init_ids, seed, horizon):
            assert horizon == 220 and len(set(init_ids)) == len(init_ids) == 6
            if self.fail_once == folder:
                Backend.fail_once = None
                raise RuntimeError("interrupted evaluation")
            events.append(("eval", folder, self.param.item()))
            # Deliberately perturb all process RNGs in addition to the local
            # evaluation generator, to verify no leak into training.
            random.random()
            np.random.random()
            torch.rand(100)
            records = []
            for slot, init in enumerate(init_ids):
                dest = folder / "rollouts" / str(slot)
                dest.mkdir(parents=True, exist_ok=True)
                np.savez(dest / "trajectory.npz", seed=seed, init=init)
                records.append(self._record(init, seed, slot, bool((init + slot + seed) % 2)))
            return records

    monkeypatch.setattr(keep_all, "Backend", Backend)
    monkeypatch.setattr(keep_all.experiment, "provenance", lambda _, *, command: {"command": command})

    def invoke(root, arm=None, seed=13, base_reference=None):
        argv = [str(root), "--task-index", "4", "--seed", str(seed), "--checkpoint", str(model)]
        keep_all.main(argv + (["--arm", arm] if arm else [])
                      + (["--base-reference", str(base_reference)] if base_reference is not None else []))

    return SimpleNamespace(run=invoke, events=events, instances=instances, backend=Backend)


def test_full_protocol_and_cached_rerun(runner, tmp_path):
    root = tmp_path / "task"
    runner.run(root)
    cfg = read_json(root / "config.json")
    assert cfg["group_size"] == cfg["train_groups"] == 6
    assert cfg["train_ids"] == list(range(6)) and cfg["eval_ids"] == list(range(20, 32))
    assert cfg["temperature"] == 1.6 and cfg["lr"] == 5e-5 and cfg["epochs"] == 2
    assert cfg["metric_profile"] == "reduced" and cfg["eval_budgets"] == [0, 12, 24, 36]
    assert "arm" not in cfg and not (root / "calibration").exists()
    assert len(runner.instances) == 2
    assert runner.instances[0].train_rng == runner.instances[1].train_rng
    first_training_weights = [v for op, p, v in runner.events if op == "train" and p.name == "group000"]
    assert first_training_weights == [0., 0.]
    assert len([p for op, p, _ in runner.events if op == "eval"]) == 4 * (1 + 2 * 3)

    base = read_json(root / "base_eval.json")
    assert base["budget"] == 0 and len(base["episodes"]) == 24
    assert {(e["init_state_id"], e["eval_slot"]) for e in base["episodes"]} == {
        (init, attempt) for init in cfg["eval_ids"] for attempt in (0, 1)}

    def pairing(e):
        return tuple(e[k] for k in ("init_state_id", "init_state_sha256", "eval_slot", "group_seed", "rng_slot", "task_id"))

    base_slots = list(map(pairing, base["episodes"]))
    assert len({(e["group_seed"], e["rng_slot"]) for e in base["episodes"]}) == 24
    for arm, expected_steps in zip(keep_all.ARMS, [6, 10]):
        dest = root / arm
        assert not (dest / "eval_0.json").exists()
        assert not (dest / "base_eval").exists()
        assert read_json(dest / "provenance.json")["command"][2] == "pathologist.grpo.keep_all"
        result = read_json(dest / "result.json")
        assert (result["train_rollouts"], result["optimizer_steps"]) == (36, expected_steps)
        assert len(list((dest / "train").glob("group*"))) == 6
        for i in range(6):
            folder = dest / "train" / f"group{i:03}"
            g = read_json(folder / "group.json")
            assert g["init_id"] == i and len(g["episodes"]) == 6 and g["scale"] == 1
            assert g["rarity_measure"] == "per_second" and g["reward_metrics"] == sorted(REDUCED_LIBERO_METRICS)
            u = read_json(folder / "update.json")
            if i == 2 or (arm == "binary_all" and i < 3):
                assert u["skipped"] == "constant_reward" and not u["epochs"]
            else:
                assert u["skipped"] is None and len(u["epochs"]) == 2
            for e in g["episodes"]:
                reward = e["success"] + (0 if arm == "binary_all" else .1 * e["rank_in_outcome"])
                assert e["reward"] == pytest.approx(reward)
        for budget in (12, 24, 36):
            ev = read_json(dest / f"eval_{budget}.json")
            assert ev["budget"] == budget and list(map(pairing, ev["episodes"])) == base_slots
            assert all((root / e["artifacts"] / "trajectory.npz").is_file() for e in ev["episodes"])
        state = torch.load(dest / "checkpoint.pt", weights_only=True)
        assert state["next_group"] == 6 and state["policy_step"] == expected_steps
    runner.run(root, "ecod_rate_rank_all")
    runner.run(root)
    assert len(runner.instances) == 2 and cfg == read_json(root / "config.json")
    with pytest.raises(ValueError, match="parameters changed"):
        runner.run(root, "binary_all", seed=14)


def test_mixed_rank_rerun_changes_only_group_admission(runner, tmp_path):
    root = tmp_path / "mixed"
    runner.run(root, "ecod_rate_rank")
    cfg = read_json(root / "config.json")
    assert cfg == {**keep_all._config(cfg["checkpoint"], 4, 13), "arms": ["ecod_rate_rank"]}
    assert not (root / "binary_all").exists()
    assert not (root / "ecod_rate_rank_all").exists()
    arm = root / "ecod_rate_rank"
    for i in range(6):
        group = arm / "train" / f"group{i:03}"
        log = read_json(group / "group.json")
        update = read_json(group / "update.json")
        assert log["rarity_measure"] == "per_second" and log["bonus_mode"] == "rank"
        assert update["skipped"] == ("homogeneous_outcome" if i < 3 else None)
        assert len(update["epochs"]) == (0 if i < 3 else 2)
    result = read_json(arm / "result.json")
    assert (result["train_rollouts"], result["optimizer_steps"]) == (36, 6)
    assert [read_json(arm / f"eval_{b}.json")["budget"] for b in (12, 24, 36)] == [12, 24, 36]


def test_direct_rate_uses_only_negative_rarity_and_reuses_matched_base(runner, tmp_path):
    old, new = tmp_path / "old", tmp_path / "direct"
    runner.run(old)
    arm = keep_all.DIRECT_RATE_ARM
    before = len(runner.events)
    runner.run(new, arm, base_reference=old)
    assert not (new / "base_eval").exists() and not (new / "base_eval.json").exists()
    assert len([p for op, p, _ in runner.events[before:] if op == "eval"]) == 12
    for i in range(6):
        root = new / arm / "train" / f"group{i:03}"
        group = read_json(root / "group.json")
        rows = group["episodes"]
        assert group["reward_mode"] == "negative_ecod_per_second" and group["lamb"] == 0
        assert all(r["reward"] == -r["area"] / r["scored_duration_s"] and "rank_in_outcome" not in r for r in rows)
        update = read_json(root / "update.json")
        assert update["skipped"] == ("constant_reward" if i == 2 else None)
    # Identical telemetry, flipped success: rewards do not change.
    def rewards(i):
        return [r["reward"] for r in read_json(new / arm / "train" / f"group{i:03}" / "group.json")["episodes"]]
    assert rewards(0) == rewards(1)
    run = direct_rate_report.compare(new)
    assert run["training"][arm]["homogeneous_groups_updated"] == 2
    assert run["training"][arm]["train_rollouts_in_updates"] == 30
    assert run["training"]["binary_all"]["train_rollouts_in_updates"] == 18
    assert direct_rate_report._overview([run])["cost_to_binary_peak"]["rollouts_saved_vs_binary"] == 0
    points = direct_rate_report._interim(new, new / arm)
    assert points[12]["successes_by_arm"] == {a: run["curves"][a][12]["successes"] for a in direct_rate_report.ARMS}


@pytest.mark.parametrize("budget", [0, 12, 36])
def test_resume_inside_evaluation_before_training_advances(runner, tmp_path, budget):
    root = tmp_path / "task"
    arm = "ecod_rate_rank_all"
    dest = root / arm
    evaluation = dest / f"eval_{budget}" if budget else root / "base_eval"
    runner.backend.fail_once = evaluation / "group001"
    with pytest.raises(RuntimeError, match="interrupted evaluation"):
        runner.run(root, arm)
    assert not (dest / "result.json").exists() and not evaluation.with_suffix(".json").exists()
    assert (evaluation / "group000" / "group.json").exists()
    if budget:
        ckpt = torch.load(dest / "checkpoint.pt", weights_only=True)
        assert ckpt["next_group"] * 6 == budget
        interrupted_weights = ckpt["weights"]["param"].item()
    else:
        interrupted_weights = 0.
    before = len(runner.events)
    runner.run(root, arm)
    # First action on restart is precisely the missing eval batch, using the
    # restored boundary weights, with no second update or base policy replay.
    assert runner.events[before] == ("eval", evaluation / "group001", interrupted_weights)
    assert len([p for op, p, _ in runner.events if op == "train"]) == 6
    assert len([p for op, p, _ in runner.events if op == "eval"]) == 16
    assert not (root / "binary_all").exists()
    cfg = read_json(root / "config.json")
    runner.run(root)
    assert len(runner.instances) == 3 and read_json(root / "config.json") == cfg
    assert len([p for op, p, _ in runner.events if op == "eval" and p.parent.name == "base_eval"]) == 4


def test_two_schedulers_racing_for_one_root_share_base(runner, tmp_path, monkeypatch):
    root = tmp_path / "racing"
    both_ready = Barrier(2)
    real_lock = keep_all.fcntl.flock

    def raced_lock(file, op):
        if str(getattr(file, "name", None)) == str(root / ".keep_all.lock"):
            both_ready.wait(timeout=10)
        return real_lock(file, op)

    monkeypatch.setattr(keep_all.fcntl, "flock", raced_lock)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(runner.run, root, arm) for arm in keep_all.ARMS]
        for job in jobs:
            job.result(timeout=30)
    assert len([p for op, p, _ in runner.events if op == "eval" and p.parent.name == "base_eval"]) == 4
    assert all((root / arm / "result.json").is_file() for arm in keep_all.ARMS)
