from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from pathologist.grpo.backend import Backend


@pytest.fixture
def backend():
    backend = Backend.__new__(Backend)
    backend.cfg = dict(group_size=2, temperature=1.)
    backend.prompt = "test task"
    backend.workers = Mock()
    backend.policy = Mock(device="cpu")
    return backend


@pytest.mark.parametrize("legacy", [False, True])
def test_rollout_slots_and_archives(backend, tmp_path, legacy):
    ids = [8, 8] if legacy else [8, 3]
    starts = [np.full((256, 256, 3), init, np.uint8).tobytes() for init in ids]
    summaries = [dict(init_state_id=init, task_id=4, task="test", success=(i == 0), steps=i+1)
                 for i, init in enumerate(ids)]
    backend.workers.receive.side_effect = [
        (raw, f"hash-{init}") for raw, init in zip(starts, ids)
    ] + [(starts[0], True, True), (starts[1], False, False), (starts[1], False, True), *summaries]
    destinations = [tmp_path / "rollouts" / str(i) for i in range(2)]

    def send(slot, cmd, arg):
        if cmd == "save":
            # The worker owns the raw archive and creates its directory.
            assert Path(arg) == destinations[slot]
            Path(arg).mkdir(parents=True)

    def sample(frames, prompt, *, temperature, generator):
        assert [int(f[0, 0, 0]) for f in frames] == ids
        assert prompt == backend.prompt and temperature == 1.
        tokens = torch.randint(256, (2, 7), generator=generator).numpy()
        return SimpleNamespace(tokens=tokens, logps=-tokens / 256.)

    backend.workers.send.side_effect = send
    backend.policy.sample.side_effect = sample
    backend.policy.decode.side_effect = lambda x, *, for_libero: x
    if legacy:
        records = backend.collect(tmp_path, ids[0], 42, 2, training=True)
    else:
        records = backend.collect_starts(tmp_path, ids, 42, 2)

    gen = torch.Generator().manual_seed(42)
    expected = np.stack([torch.randint(256, (2, 7), generator=gen).numpy() for _ in range(2)])
    assert backend.policy.sample.call_count == 2  # one full tile per control step
    assert backend.workers.send.call_args_list == [
        call(0, "reset", ids[0]), call(1, "reset", ids[1]),
        call(0, "step", expected[0, 0].tolist()), call(1, "step", expected[0, 1].tolist()),
        call(1, "step", expected[1, 1].tolist()),  # slot 0 terminated
        call(0, "save", str(destinations[0])), call(1, "save", str(destinations[1])),
    ]
    for i, dest in enumerate(destinations):
        assert records[i] == dict(init_state_id=ids[i], task_id=4, task="test", steps=i+1,
                                  success=(i == 0), init_state_sha256=f"hash-{ids[i]}",
                                  group_seed=42, rng_slot=i)
        with np.load(dest / "policy.npz", allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["tokens"], expected[:i+1, i])
            np.testing.assert_array_equal(archive["old_logps"], -expected[:i+1, i] / 256.)


@pytest.mark.parametrize("ids", [[], [5], [5, 6, 7]])
def test_wrong_tile_size_before_any_reset(backend, tmp_path, ids):
    with pytest.raises(ValueError, match="group_size"):
        backend.collect_starts(tmp_path, ids, 42, 2)
    backend.workers.send.assert_not_called()


@pytest.mark.parametrize("ids", [None, [5, 5], [5, 9, 5]])
def test_repeated_id_requires_identical_settled_state(backend, tmp_path, ids):
    size = 2 if ids is None else len(ids)
    backend.cfg["group_size"] = size
    backend.workers.receive.side_effect = [(b"", f"hash-{i}") for i in range(size)]
    with pytest.raises(RuntimeError, match="different settled simulator states"):
        if ids is None:
            backend.collect(tmp_path, 5, 42, 2, training=False)
        else:
            backend.collect_starts(tmp_path, ids, 42, 2)
    backend.policy.sample.assert_not_called()
