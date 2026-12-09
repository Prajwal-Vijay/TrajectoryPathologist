"""Connect the OpenVLA sampler to batched, independently stepped LIBERO robots."""
from __future__ import annotations

import operator

import numpy as np
import torch

from .policy import OpenVLAPolicy
from .sim_worker import Workers


class Backend:
    def __init__(self, cfg):
        torch.manual_seed(cfg["seed"])
        self.cfg = cfg
        policy_kwargs = {"batch_tile": cfg["batch_tile"]} if "batch_tile" in cfg else {}
        self.policy = OpenVLAPolicy.from_pretrained(cfg["checkpoint"], **policy_kwargs)
        self.workers = Workers(cfg["group_size"], cfg["horizon"], task_index=cfg.get("task_index", 0))
        self.prompt = self.workers.instruction
        self._params = {k: v for k, v in self.policy.named_parameters() if v.requires_grad}
        if not self._params:
            raise RuntimeError("no trainable OpenVLA adapters")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.workers.close()

    def parameters(self):
        return list(self._params.values())

    def snapshot(self):
        return {k: v.detach().cpu() for k, v in self._params.items()}

    @torch.no_grad()
    def restore(self, state):
        if self._params.keys() != state.keys():
            raise ValueError("adapter snapshot and trainable module sets disagree")
        for k, v in state.items():
            self._params[k].copy_(v)

    def log_prob(self, frames, tokens):
        return self.policy.log_prob(frames, self.prompt, tokens, temperature=self.cfg["temperature"])

    @staticmethod
    def rgb(raw):
        return np.frombuffer(raw, dtype=np.uint8).reshape((256, 256, 3))

    def collect(self, folder, init_id, seed, horizon, *, training):
        return self._collect(folder, (init_id,) * self.cfg["group_size"], seed, horizon)

    def collect_starts(self, folder, init_ids, seed, horizon):
        """Collect one eval/screen rollout per slot, in init_ids order.

        Slots share a policy batch, not a reward group. Each worker saves its
        own episode under rollouts/<slot>; returned records use the same order.
        """
        return self._collect(folder, init_ids, seed, horizon)

    def _collect(self, folder, init_ids, seed, horizon):
        w, size = self.workers, self.cfg["group_size"]
        init_ids = tuple(operator.index(init_id) for init_id in init_ids)
        if len(init_ids) != size:
            raise ValueError(f"expected group_size={size} initial-state IDs, got {len(init_ids)}")
        for i, init_id in enumerate(init_ids):
            w.send(i, "reset", init_id)
        resets = [w.receive(i) for i in range(size)]
        hashes = {}
        for init_id, (_, digest) in zip(init_ids, resets):
            if hashes.setdefault(init_id, digest) != digest:
                raise RuntimeError("same initial-state ID produced different settled simulator states")
        frames = [self.rgb(raw) for raw, _ in resets]
        tokens, logps = [[] for _ in frames], [[] for _ in frames]
        active = set(range(size))
        gen = torch.Generator(device=self.policy.device).manual_seed(seed)
        for t in range(horizon):
            # Keep slot order and RNG allocation constant across arms, even
            # when a sibling terminates earlier. Never step or record a padded
            # rollout. Only real measurements enter the ECDF or optimizer.
            sample = self.policy.sample(frames, self.prompt, temperature=self.cfg["temperature"], generator=gen)
            # The worker applies the gripper convention exactly once.
            natural = self.policy.decode(sample.tokens, for_libero=False)
            for i in sorted(active):
                w.send(i, "step", natural[i].tolist())
                tokens[i].append(sample.tokens[i].copy())
                logps[i].append(sample.logps[i].copy())
            for i in sorted(active):
                raw, _, done = w.receive(i)
                frames[i] = self.rgb(raw)
                if done:
                    active.remove(i)
            if not active:
                break
            if (t + 1) % 50 == 0:
                print(f"  {t + 1}/{horizon} control steps, {len(active)}/{size} active", flush=True)
        if active:
            raise RuntimeError("simulator did not terminate at requested horizon")
        for i in range(size):
            dest = folder / "rollouts" / str(i)
            w.send(i, "save", str(dest.resolve()))
        records = []
        for i in range(size):
            rec = w.receive(i)
            if rec["steps"] != len(tokens[i]):
                raise RuntimeError("simulator and policy action clocks disagree")
            rec.update(init_state_sha256=resets[i][1], group_seed=seed, rng_slot=i)
            dest = folder / "rollouts" / str(i)
            np.savez_compressed(dest / "policy.npz", tokens=np.stack(tokens[i]), old_logps=np.stack(logps[i]))
            records.append(rec)
        return records
