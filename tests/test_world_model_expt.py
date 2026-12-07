"""End-to-end smoke test of the world-model experiment on synthetic REASSEMBLE files."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("h5py")
pytest.importorskip("cv2")


def _run(*args: str) -> None:
    subprocess.run([sys.executable, "-m", *args], check=True, capture_output=True)


def test_pipeline_runs_end_to_end(tmp_path: Path) -> None:
    h5, feats, runs, al, rep = (tmp_path / n for n in ("h5", "features", "runs", "al", "report"))
    _run("world_model_expt.make_synthetic", "--out-dir", str(h5), "--files", "4", "--segments", "6")
    _run("world_model_expt.extract_features", "--data-root", str(h5), "--out-dir", str(feats), "--encoder", "pixels")
    assert len(list(feats.glob("*.npz"))) == 4
    _run("world_model_expt.train_eval", "--features-dir", str(feats), "--out-dir", str(runs),
         "--epochs", "2", "--ensemble", "2", "--test-frac", "0.25")
    for cfg in ("concat", "balanced", "balanced_dropout"):
        assert (runs / cfg / "steps.csv").exists()
    _run("world_model_expt.active_learning", "--features-dir", str(feats), "--out-dir", str(al),
         "--init", "4", "--batch", "4", "--rounds", "1", "--repeats", "1", "--epochs", "2", "--ensemble", "2",
         "--test-frac", "0.25")
    _run("world_model_expt.analyze", "--runs-dir", str(runs), "--al-dir", str(al), "--out-dir", str(rep))
    assert "Q1" in (rep / "report.md").read_text()
