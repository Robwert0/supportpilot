# SupportPilot

A banking customer-support assistant built step by step, from a NumPy classifier written from
scratch to a fine-tuned, self-served open-weight model, with every result measured and
reproducible from this repo.

Data: [BANKING77](https://huggingface.co/datasets/legacy-datasets/banking77)
(Casanueva et al., 2020; 13,083 customer messages, 77 intents, CC-BY-4.0; see `docs/data/banking77.md`). The test split is used once per model and
never for tuning.

## Results

Intent classification on BANKING77. Validation is 10% of the training split (stratified, seed 0);
hyperparameters are chosen on validation only.

| Model | Val acc | Test acc | Test macro-F1 | Test ECE (15 bins) | Train time |
|---|---|---|---|---|---|
| Softmax regression on TF-IDF, NumPy from scratch | 0.855 | 0.871 | 0.871 | 0.254 | 2.9 s (CPU) |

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
it is right 87% of the time, hence the high ECE. Temperature scaling (Task 9) addresses this.

Full record: `results/intent_numpy.json`; test confusion matrix: `results/intent_numpy_confusion.npy`.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and Python 3.14.

```bash
uv sync
uv run pytest                                  # fast CPU tests
uv run python scripts/train_intent_numpy.py    # downloads BANKING77, trains, writes results/
```

The training script is deterministic: running it twice gives identical metrics (only
`train_seconds` varies). GPU, slow and network tests are opt-in: `uv run pytest -m gpu`.

## Status

Milestone 1 (classic ML foundations): Tasks 1–7 done; next are a PyTorch embedding-bag model,
temperature scaling and profiling. Design: `docs/superpowers/specs/2026-11-23-supportpilot-design.md`;
plan: `docs/superpowers/plans/2026-11-23-supportpilot-milestone-1.md`.
