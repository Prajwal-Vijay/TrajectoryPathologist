# World-model probe on REASSEMBLE (`WM_expt` branch)

A small, offline experiment for the three research questions:

1. **Where is a world model unreliable, per sensing modality?**
2. **Does a high-dimensional modality (vision) crowd out low-dimensional ones (force/torque, proprioception)?**
3. **Is the model's own uncertainty a better guide to new data than random choice?**

It trains an ensemble of small world models on REASSEMBLE and measures, for
every test step, each modality's prediction error and the ensemble's
disagreement, broken down by high-level action (pick / place / insert /
remove) and by success or failure.

## Design

| Piece | Choice | Why |
|---|---|---|
| Inputs | Vision: frozen DINOv2 ViT-S/14 CLS embedding of one camera (384-d). Proprioception: joint positions, joint velocities, gripper (16-d). Force/torque: measured wrist force + torque (6-d). All resampled to 10 Hz. | Frozen vision features keep training cheap; the dimension gap between modalities is the point of Q2. |
| Model | MLP trunk over the last 3 steps of all modalities, **one prediction head per modality**, residual (predicts the change). Ensemble of 5, each on a bootstrap sample with early stopping on held-out episodes. | Separate heads make "which modality's prediction is wrong" measurable. Ensemble variance gives epistemic uncertainty. |
| Action-free | REASSEMBLE stores observations, not commands, so the model predicts the next observation from recent history. | Keep in mind when interpreting: errors include what the operator decided to do next. |
| Split | By recording (train/test never share a recording). | Avoids leakage between neighbouring frames. |
| Loss settings | `concat` (mean over all dimensions, so vision's 384 dims dominate), `balanced` (each modality weighted equally), `balanced_dropout` (+ randomly blanking a whole input modality, p = 0.3). | Q2. |
| Reference | A "copy the last observation" baseline per modality. | Tells you whether the model actually predicts anything. |
| Active learning | Grow the training set by whole high-level episodes, picked at random or by highest ensemble disagreement; track test error on insert/remove. | Q3, offline. |

**What this can and cannot show.** Per-modality heads show *which modality's
prediction* fails and where. They do not identify the physical cause
(friction, mass, misalignment): that is not identifiable from prediction error
alone, and is left as an open question.

## Running on the real data

Use the project environment, plus PyTorch:

```bash
conda activate trajectory-pathologist
pip install torch tabulate        # GPU build if you have one

# 1. Features (DINOv2 downloads once via torch.hub; use --device cuda if available).
#    Start with ~20 files to check everything, then run all.
python -m world_model_expt.extract_features \
    --data-root /path/to/REASSEMBLE --out-dir wm_features \
    --camera hand --encoder dinov2 --hz 10 --device cuda --max-files 20

# 2. Train and score (three loss settings).
python -m world_model_expt.train_eval --features-dir wm_features --out-dir wm_runs --verbose

# 3. Active learning (random vs disagreement), 3 repeats.
python -m world_model_expt.active_learning --features-dir wm_features --out-dir wm_al

# 4. Tables and figures -> wm_report/report.md
python -m world_model_expt.analyze --runs-dir wm_runs --al-dir wm_al --out-dir wm_report
```

Try `--camera hama1` as well: the external view sees less of the contact than
the wrist camera, so the vision/force contrast may differ.

## Outputs

* `wm_runs/<config>/steps.csv`: one row per test step: labels, `err_*`
  (ensemble-mean squared error), `dis_*` (ensemble variance), `naive_*`
  (copy-last baseline), all in per-dimension standardized units.
* `wm_runs/<config>/input_ablation.csv`: each head's error when one input
  modality is blanked (how much the model relies on each sense).
* `wm_report/report.md` with figures:
  error and disagreement by action (fig 1-2), a timeline of one test recording
  (fig 3), per-head error under each loss setting (fig 4), active-learning
  curves (fig 5).

What to look for:

* **Q1:** relative force/torque and proprioception error higher on
  insert/remove than vision's, and disagreement tracking error (Spearman in the
  report). Check the failed-vs-successful table too.
* **Q2:** force/torque head error lower under `balanced` than `concat`; input
  ablation showing whether the model ignores force/torque when it's available.
* **Q3:** the disagreement curve below the random curve on insert/remove,
  beyond the spread across repeats.
* **Sanity:** skill over the copy-last baseline should be positive; if a
  modality's skill is near zero the model is not learning it, and conclusions
  about that modality are weak.

## Smoke test (synthetic data)

`make_synthetic.py` writes small REASSEMBLE-format files so the pipeline can be
tested without the dataset. Those numbers only show that the code runs.

```bash
python -m pytest -q tests/test_world_model_expt.py
```
