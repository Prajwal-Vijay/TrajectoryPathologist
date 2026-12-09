"""Private local pipe to a persistent LIBERO process (optionally its own Python)."""
from __future__ import annotations

import hashlib
import operator
import os
import subprocess
import sys
import traceback
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np


def serve(fd, horizon, task_index=0):
    from .libero import make_env

    conn = Connection(fd)
    env = None
    try:
        import cv2
        import libero.libero
        cv2.setNumThreads(1)
        env = make_env(task_index=task_index, max_steps=horizon)
        repo = Path(libero.libero.__file__).resolve().parent
        rev = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=False)
        conn.send(("ready", (env.instruction, {
            **env.task.metadata(), "instruction": env.instruction,
            "python": sys.executable, "libero": str(repo),
            "libero_revision": rev.stdout.strip() if rev.returncode == 0 else None,
            "n_init_states": env.num_init_states, "render": os.environ.get("MUJOCO_GL"),
        })))
        while True:
            cmd, value = conn.recv()
            if cmd == "reset":
                env.reset(value)
                # The policy owns JPEG/resize/crop. Transfer only the upright
                # raw sensor frame, never the processed RGB returned by reset.
                frame = env.episode.frames[-1][::-1, ::-1]
                state = np.ascontiguousarray(env.episode.records[0]["sim_state"])
                conn.send(("ok", (frame.tobytes(), hashlib.sha256(state.tobytes()).hexdigest())))
            elif cmd == "step":
                _, success, done = env.step(value)
                frame = env.episode.frames[-1][::-1, ::-1]
                conn.send(("ok", (frame.tobytes(), bool(success), bool(done))))
            elif cmd == "save":
                env.episode.save(value)
                conn.send(("ok", env.episode.summary()))
            elif cmd == "close":
                break
            else:
                raise ValueError(f"unknown worker command {cmd}")
    except EOFError:
        pass
    except BaseException:
        conn.send(("error", traceback.format_exc()))
        raise
    finally:
        if env is not None:
            env.close()
        conn.close()


class Workers:
    def __init__(self, size, horizon, task_index=0):
        self.children = []
        task_index = operator.index(task_index)
        executable = os.environ.get("GRPO_SIM_PYTHON", sys.executable)
        try:
            for _ in range(size):
                parent, child = Pipe()
                try:
                    env = os.environ.copy()
                    env.setdefault("MUJOCO_GL", "egl")
                    env.setdefault("PYOPENGL_PLATFORM", "egl")
                    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
                        env[var] = "1"
                    # Restrict environment-specific loader paths to the worker.
                    if "GRPO_SIM_LD_LIBRARY_PATH" in env:
                        env["LD_LIBRARY_PATH"] = env["GRPO_SIM_LD_LIBRARY_PATH"]
                    proc = subprocess.Popen(
                        [executable, "-m", "pathologist.grpo.sim_worker", str(child.fileno()),
                         str(horizon), str(task_index)],
                        pass_fds=(child.fileno(),), env=env,
                    )
                finally:
                    child.close()
                self.children.append((parent, proc))
            ready = [self.receive(i, "ready") for i in range(size)]
            if any(item != ready[0] for item in ready):
                raise ValueError("workers disagree about task or simulator")
            self.instruction, self.provenance = ready[0]
            if self.provenance.get("task_id") != task_index:
                raise ValueError(f"simulator did not open requested Spatial task {task_index}")
        except BaseException:
            self.close()
            raise

    def send(self, index, cmd, arg):
        self.children[index][0].send((cmd, arg))

    def receive(self, index, expected="ok"):
        conn, proc = self.children[index]
        try:
            tag, payload = conn.recv()
        except EOFError as exc:
            raise RuntimeError(f"LIBERO worker {index} exited ({proc.poll()})") from exc
        if tag != expected:
            raise RuntimeError(f"LIBERO worker {index}: {payload}")
        return payload

    def close(self):
        for conn, proc in self.children:
            try:
                if proc.poll() is None:
                    conn.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
            conn.close()
        for _, proc in self.children:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait()
        self.children.clear()


if __name__ == "__main__":
    serve(*map(int, sys.argv[1:]))
