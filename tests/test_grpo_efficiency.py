import json

import numpy as np
import pytest

from pathologist.grpo import efficiency as report


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def _seed(seed, phase, i):
    return int(np.random.SeedSequence([seed, phase, i]).generate_state(1)[0])


def _pilot(root, task=4, seed=37, base=6, binary=(6, 12, 9), rank=(10, 2, 15)):
    cfg = dict(task_index=task, seed=seed, group_size=6, train_groups=6, train_ids=list(range(6)),
               eval_ids=list(range(20, 32)), eval_seed=37, eval_attempts_per_start=2,
               eval_budgets=[0, 12, 24, 36], epochs=2)
    _write(root / "config.json", cfg)

    def episode(init, group_seed, rng, success):
        return dict(task_id=task, init_state_id=init, init_state_sha256=f"{task*100 + init:064x}",
                    group_seed=group_seed, rng_slot=rng, success=success)

    def evaluation(path, budget, step, count):
        eps = []
        for i, init in enumerate(cfg["eval_ids"]):
            for slot in (0, 1):
                batch = slot * 2 + i // 6
                group_seed = _seed(cfg["eval_seed"], 2, batch)
                rel = path.with_suffix("").relative_to(root) / f"group{batch:03}" / "rollouts" / str(i % 6)
                eps.append(dict(episode(init, group_seed, i % 6, i * 2 + slot < count), eval_slot=slot, artifacts=str(rel)))
        # Deliberately change file order: pairing by list index is wrong.
        _write(path, dict(budget=budget, policy_step=step, episodes=eps if budget == 0 else eps[::-1]))

    evaluation(root / "base_eval.json", 0, 0, base)
    for arm, curve in zip(report.ARMS, (binary, rank)):
        step = 0
        for i, init in enumerate(cfg["train_ids"]):
            group_seed = _seed(seed, 1, i)
            eps = []
            # 2 all-failure, 2 all-success, 2 mixed; rank ties exactly in group 0.
            ys = [bool(i in (1, 4) or (i in (2, 5) and j % 2)) for j in range(6)]
            rates = [float(0 if i == 0 else j) for j in range(6)]
            for j, (y, rate) in enumerate(zip(ys, rates)):
                ep = dict(episode(init, group_seed, j, y), rollout=j, reward=int(y))
                if arm == report.RANK:
                    r = 1 + len({v for z, v in zip(ys, rates) if z == y and v > rate})
                    ep.update(rank_in_outcome=r, rarity_per_second=rate, reward=y + .1*r)
                eps.append(ep)
            folder = root / arm / "train" / f"group{i:03}"
            _write(folder / "group.json", dict(phase="train", arm=arm, task=f"libero_spatial:{task}",
                                               init_id=init, seed=group_seed, group_index=i, policy_step=step,
                                               episodes=eps[::-1]))
            skip = len({e["reward"] for e in eps}) == 1
            epochs = [] if skip else [{}, {}]
            step += len(epochs)
            _write(folder / "update.json", dict(skipped="constant_reward" if skip else None,
                                                epochs=epochs, policy_step=step))
            if i % 2:
                budget = (i + 1) * 6
                evaluation(root / arm / f"eval_{budget}.json", budget, step, curve[i // 2])
        _write(root / arm / "result.json", dict(train_rollouts=36, optimizer_steps=step, held_out_episodes=24,
                                                held_out_successes=curve[-1]))
    return root


def test_cli_measures_both_endpoints_on_training_cost_and_keeps_seeds_separate(tmp_path):
    a = _pilot(tmp_path / "a")
    b = _pilot(tmp_path / "b", seed=41, rank=(6, 3, 5))
    c = _pilot(tmp_path / "c", task=2, base=23, binary=(15, 20, 20), rank=(24, 21, 21))
    output = tmp_path / "report"
    report.main([str(b), str(c), str(a), "--output", str(output)])
    data = json.loads((output / "summary.json").read_text())
    assert data["runs_with_observed_joint_improvement"] == 1 and data["total_task_seed_runs"] == 3
    assert data["exposure_across_input_runs"] == dict(total_train_rollouts=216, distinct_eval_episodes=504,
                                                      total_generated_episodes=720, discarded_train_rollouts=90,
                                                      shared_base_eval_episodes=72)
    assert [t["task_index"] for t in data["tasks"]] == [2, 4]
    assert {p.name for p in output.iterdir()} == {"summary.json", "learning_curve_task_2.png", "learning_curve_task_4.png"}
    for t in data["tasks"]:
        assert (output / t["figure"]).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    ceiling, = data["tasks"][0]["runs"]
    assert ceiling["cost_to_base_plus_10pp"]["target_success"] > 1  # Do not clamp an impossible threshold.
    assert ceiling["cost_to_base_plus_10pp"]["first_measured_budget"] == dict.fromkeys(report.ARMS)
    assert ceiling["cost_to_base_plus_10pp"]["rollouts_saved_by_rank"] is None
    assert ceiling["secondary_cost_to_binary_peak"]["first_measured_budget"] == dict.fromkeys(report.ARMS, 0)
    assert ceiling["secondary_cost_to_binary_peak"]["rollouts_saved_by_rank"] == 0
    assert not ceiling["observed_joint_improvement"]

    run, other_seed = data["tasks"][1]["runs"]
    assert [r["seed"] for r in (run, other_seed)] == [37, 41]
    # Rank reaches the shared target early on one seed, but neither the seed
    # mean nor its cost excludes the seed that misses it at all checkpoints.
    avg = data["tasks"][1]["seed_mean"]
    assert avg["training_seeds"] == [37, 41]
    assert avg["final_rank_minus_binary"] == pytest.approx((15+5-2*9)/48)
    assert avg["cost_to_base_plus_10pp"]["first_measured_budget"] == {report.BINARY: 24, report.RANK: 36}
    assert avg["cost_to_base_plus_10pp"]["rollouts_saved_by_rank"] == -12
    assert not avg["observed_joint_improvement"]
    cost = run["cost_to_base_plus_10pp"]
    assert cost["target_success"] == .35 and cost["first_measured_budget"] == {report.BINARY: 24, report.RANK: 12}
    assert cost["rollouts_saved_by_rank"] == 12 and run["observed_joint_improvement"]
    assert run["secondary_cost_to_binary_peak"]["rollouts_saved_by_rank"] == -12
    assert other_seed["cost_to_base_plus_10pp"]["first_measured_budget"] == {report.BINARY: 24, report.RANK: None}
    assert other_seed["cost_to_base_plus_10pp"]["rollouts_saved_by_rank"] is None
    assert not other_seed["observed_joint_improvement"]
    deltas = [0]*4 + [.5, 1, 1, .5] + [0]*4
    assert [s["rank_minus_binary"] for s in run["endpoint_paired_starts"]] == deltas
    assert run["primary"]["rank_minus_binary_success"] == .25  # The endpoint, not either arm's peak.
    draws = np.random.default_rng(1287).choice(deltas, (10000, 12), replace=True)
    assert run["primary"]["paired_start_bootstrap_95"] == pytest.approx(np.quantile(draws.mean(1), [.025, .975]))
    assert run["exposure"] == dict(matched_eval_starts=12, matched_eval_slots=24, shared_base_eval_episodes=24,
                                   post_training_eval_episodes_by_arm=dict.fromkeys(report.ARMS, 72),
                                   distinct_eval_episodes=168, total_train_rollouts=72, total_generated_episodes=240)
    for arm, used, homogeneous, steps in [(report.BINARY, 12, 0, [0, 0, 2, 4]), (report.RANK, 30, 3, [0, 2, 6, 10])]:
        info = run["arms"][arm]
        assert [p["budget"] for p in info["learning_curve"]] == [0, 12, 24, 36]
        assert [p["optimizer_steps"] for p in info["learning_curve"]] == steps
        assert info["training"]["train_rollouts_in_updates"] == used
        assert info["training"]["discarded_train_rollouts"] == 36 - used
        assert info["training"]["homogeneous_groups_updated"] == homogeneous
    assert run["arms"][report.RANK]["training"]["groups_by_outcome"]["all_success"] == {"attempted": 2, "updated": 2}


def test_faster_or_higher_alone_is_not_joint_improvement(tmp_path):
    root = _pilot(tmp_path / "a", binary=(6, 12, 14), rank=(24, 12, 13))
    run = report._run(root, {})
    assert run["cost_to_base_plus_10pp"]["rollouts_saved_by_rank"] == 12
    assert run["primary"]["rank_minus_binary_success"] < 0 and not run["observed_joint_improvement"]
    root = _pilot(tmp_path / "b", binary=(6, 7, 8), rank=(24, 12, 13))
    run = report._run(root, {})
    assert run["cost_to_base_plus_10pp"]["first_measured_budget"] == {report.BINARY: None, report.RANK: 12}
    assert run["cost_to_base_plus_10pp"]["rollouts_saved_by_rank"] is None
    assert run["primary"]["rank_minus_binary_success"] > 0 and not run["observed_joint_improvement"]


@pytest.mark.parametrize("filename,keys,value,error", [
    ("config.json", ["train_ids"], [20], "overlapping"),
    ("config.json", ["seed"], 91, "training seed"),
    ("config.json", ["eval_seed"], 91, "group_seed"),
    ("config.json", ["eval_budgets"], [0, 12, 36], "eval_budgets"),
    ("binary_all/eval_12.json", ["budget"], 24, "budget"),
    ("binary_all/eval_24.json", ["policy_step"], 4, "policy_step"),
    ("binary_all/eval_36.json", ["episodes", 0, "artifacts"], "base_eval/group003/rollouts/5", "reused episode"),
    ("binary_all/eval_12.json", ["episodes"], [], "episode records"),
    ("binary_all/eval_12.json", ["episodes", 0, "eval_slot"], 0, "duplicate"),
    ("binary_all/eval_12.json", ["episodes", 0, "init_state_id"], 200, "held-out"),
    ("ecod_rate_rank_all/eval_36.json", ["episodes", 0, "rng_slot"], 3, "rng_slot"),
    ("ecod_rate_rank_all/eval_36.json", ["episodes", 0, "group_seed"], 1234, "group_seed"),
    ("ecod_rate_rank_all/eval_36.json", ["episodes", 0, "init_state_sha256"], "a"*64, "hash mismatch"),
    ("base_eval.json", ["episodes", 0, "task_id"], 3, "task_id"),
    ("base_eval.json", ["episodes", 0, "success"], "0", "binary simulator success"),
    ("ecod_rate_rank_all/train/group005/group.json", ["episodes", 1, "rank_in_outcome"], 6, "within-outcome"),
    ("binary_all/train/group001/group.json", ["episodes", 1, "reward"], .4, "equal simulator outcomes"),
    ("binary_all/train/group001/update.json", ["skipped"], None, "constant rewards"),
    ("ecod_rate_rank_all/train/group001/update.json", ["skipped"], "homogeneous_outcome", "constant rewards"),
    ("ecod_rate_rank_all/train/group001/update.json", ["policy_step"], 4, "step history"),
    ("binary_all/result.json", ["train_rollouts"], 12, "train_rollouts"),
    ("binary_all/result.json", ["optimizer_steps"], 8, "optimizer_steps"),
    ("binary_all/result.json", ["held_out_successes"], 12, "held_out_successes"),
])
def test_corrupt_inputs_publish_nothing(tmp_path, filename, keys, value, error):
    root = _pilot(tmp_path / "pilot")
    path = root / filename
    obj = json.loads(path.read_text())
    part = obj
    for key in keys[:-1]:
        part = part[key]
    part[keys[-1]] = value
    _write(path, obj)
    with pytest.raises(ValueError, match=error):
        report.analyze([root], tmp_path / "report")
    assert not (tmp_path / "report").exists()


def test_duplicate_or_incomplete_roots_fail_before_any_publication(tmp_path):
    a = _pilot(tmp_path / "a")
    b = _pilot(tmp_path / "b", seed=41)
    output = tmp_path / "report"
    with pytest.raises(ValueError, match="duplicate task/seed"):
        report.analyze([a, a], output)
    (b / report.RANK / "result.json").unlink()
    with pytest.raises(ValueError, match="result.json"):
        report.analyze([a, b], output)
    assert not output.exists()


def test_distinct_heldout_starts_cannot_alias_a_training_state(tmp_path):
    root = _pilot(tmp_path / "pilot")
    # Keep every arm, budget and slot internally matched. The state behind held-out
    # ID 20 is *the same* settled state seen during training under ID 0.
    for path in (root / "base_eval.json", *root.glob("*/eval_*.json")):
        ev = json.loads(path.read_text())
        for ep in ev["episodes"]:
            if ep["init_state_id"] == 20:
                ep["init_state_sha256"] = f"{400:064x}"
        _write(path, ev)
    with pytest.raises(ValueError, match="different start IDs share"):
        report._run(root, {})
