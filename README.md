# SupportPilot

A banking customer-support assistant built step by step, from a NumPy classifier written from
scratch to a fine-tuned, self-served open-weight model, with every result measured and
reproducible from this repo.

Data: [BANKING77](https://huggingface.co/datasets/legacy-datasets/banking77)
(Casanueva et al., 2020; 13,083 customer messages, 77 intents, CC-BY-4.0; see
`docs/data/banking77.md`). Training, vocabulary construction and temperature fitting exclude
the test split.

## Results

Intent classification on BANKING77. Validation is 10% of the training split (stratified, seed 0);
hyperparameters are chosen on validation only.

| Model | Val acc | Test acc | Test macro-F1 | Test ECE (15 bins) | Train time |
|---|---|---|---|---|---|
| Softmax regression on TF-IDF, NumPy from scratch | 0.855 | 0.871 | 0.871 | 0.254 | 2.9 s (CPU) |
| Mean embedding bag + linear classifier, PyTorch | 0.896 | 0.897 | 0.897 | 0.019 | 15.4 s (GPU) |

PyTorch ECE is after temperature scaling; the NumPy baseline has no temperature scaling.
Times are from the recorded runs and depend on hardware.

**Softmax regression (Milestone 1, Task 7).** TF-IDF features (vocabulary 2,279 words, fitted on
the training part only) and a softmax regression with hand-derived gradients, checked against
numerical gradients. A 6-run grid on validation macro-F1 picked `lr = 2.0`, `l2 = 1e-5`
(30 epochs, batch 64):

| lr \ l2 | 1e-5 | 1e-4 | 1e-3 |
|---|---|---|---|
| 0.5 | 0.754 | 0.748 | 0.674 |
| 2.0 | **0.852** | 0.845 | 0.685 |

The larger learning rate mattered (at 0.5 the loss was still falling after 30 epochs), and too
much L2 regularisation cost about 17 points. The best values sit at the edge of the grid, so a
wider search may help. The model is underconfident: its mean confidence on test is 0.62 while
it is right 87% of the time, hence the high ECE. This baseline does not apply temperature scaling.

Full record: `results/intent_numpy.json`; test confusion matrix: `results/intent_numpy_confusion.npy`.

**PyTorch intent model ** A training-only vocabulary of 1,435 entries
feeds a mean `EmbeddingBag` with 128-dimensional learned vectors, dropout 0.2 and a linear
classifier over 77 intents. Adam uses `lr = 0.001` and batches of 64. Training stops after
5 epochs without improved validation macro-F1, with a limit of 100 epochs. The recorded run
completed 61 epochs; the best weights were restored before calibration and test evaluation.
Test accuracy is 89.68%, compared with 87.08% for the NumPy baseline: a gain of 2.60 percentage
points. Validation accuracy is 89.63% and test macro-F1 is 89.71%.

Temperature was fitted on validation logits only (`T = 1.1213`) and reused on test. It leaves
predicted intents unchanged. In this run, ECE slightly increased after scaling:

| Split | ECE before scaling | ECE after scaling |
|---|---|---|
| Validation | 0.0306 | 0.0324 |
| Test | 0.0151 | 0.0187 |

Temperature fitting minimizes cross-entropy, so an improvement in ECE is not guaranteed.
The current results do not record cross-entropy before and after scaling, so they do not
establish whether that objective improved.

Full record: `results/intent_torch.json`; checkpoint: `artifacts/intent_torch.pt` (weights,
vocabulary, label names, model configuration and temperature). The stored JSON still reports
`max_epochs = 30`, a metadata error from before the script was corrected to use `MAX_EPOCHS = 100`.

## Profiling

`scripts/profile_intent_torch.py` records 20 training batches after 5 warm-up batches, including
CPU and CUDA activity and input shapes. It exports `results/profile_intent_torch.json` and
prints the top 10 operations by CPU self time and GPU self time. The recorded trace used an
NVIDIA GeForce RTX 5070 Ti, batch size 64 and Adam at `lr = 0.0001` (the training script uses
`0.001`).

| Region | CPU-side elapsed time across 20 batches |
|---|---|
| Batch loading and collation | 1.57 ms |
| Transfer to GPU | 4.00 ms |
| Forward pass and loss | 5.93 ms |
| Backward pass | 27.38 ms |
| Optimizer update | 5.33 ms |

Backward has the largest CPU-side region time. The trace contains 700 GPU kernel executions
with summed durations of 2.38 ms; CPU kernel-launch calls total 12.87 ms. This suggests that
host-side coordination and launching many small kernels are substantial costs for this small
model. A next experiment would compare larger batches and less frequent `loss.item()` calls,
which currently retrieve a GPU scalar on every batch. Region times include nested calls and
waiting; CPU and GPU activity can overlap, and profiling adds overhead, so these numbers are
not an uninstrumented training benchmark.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and Python 3.14.

```bash
uv sync
uv run pytest                                  # fast CPU tests
uv run python scripts/train_intent_numpy.py    # downloads BANKING77, trains, writes results/
uv run python scripts/train_intent_torch.py    # trains, calibrates, writes results/ and artifacts/
uv run python scripts/profile_intent_torch.py  # writes the trace and prints profiling tables
```

PyTorch scripts use CUDA when available and otherwise fall back to CPU. The model checkpoint
is saved separately from the results JSON; the profiler uses a fresh model and does not replace
that checkpoint. Both training scripts use seed 0. The NumPy script has reproduced identical
metrics across runs (only `train_seconds` varies); exact PyTorch reproducibility across GPU
runs and a clean-clone reproduction check remain to be verified.

GPU, slow and network tests are opt-in: `uv run pytest -m gpu` selects GPU tests.

Project checks:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest
```

## Status

Milestone 1 (classic ML foundations): NumPy and PyTorch classifiers, temperature fitting and
a CPU/CUDA profiling run are implemented with recorded results. The latest temperature fit
did not reduce ECE. Remaining wrap-up work includes regenerating the corrected run metadata,
checking calibration cross-entropy, running the project checks and verifying reproduction
from a clean clone. The next development stage is help-centre retrieval and evaluation.

Design: `docs/superpowers/specs/2026-11-23-supportpilot-design.md`;
plan: `docs/superpowers/plans/2026-11-23-supportpilot-milestone-1.md`.
