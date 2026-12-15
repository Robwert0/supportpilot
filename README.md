# SupportPilot

A banking customer-support assistant built step by step, from a NumPy classifier written from
scratch to a fine-tuned, self-served open-weight model, with every result measured and
reproducible from this repo.

Data: [BANKING77](https://huggingface.co/datasets/legacy-datasets/banking77)
(Casanueva et al., 2020; 13,083 customer messages, 77 intents, CC-BY-4.0; see
`docs/data/banking77.md`). Training, vocabulary construction and temperature fitting exclude
the test split.

## What Milestone 1 demonstrates

- Implemented TF-IDF and softmax regression in NumPy, with hand-derived gradients checked
  against finite differences and classification metrics checked against scikit-learn.
- Trained a PyTorch embedding-bag classifier on an RTX 5070 Ti, using a stratified validation
  split, a training-only vocabulary, early stopping and restoration of the best model weights.
- Measured held-out accuracy, macro-F1 and calibration error; fitted temperature on validation
  data and profiled CPU/CUDA operations over 20 training batches after 5 warm-up batches.
- Reproduced the recorded accuracy and macro-F1 in a fresh clone and virtual environment
  using locked dependencies. The verification details and numerical limits are below.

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

**PyTorch intent model.** A training-only vocabulary of 1,435 entries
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
vocabulary, label names, model configuration and temperature). The epoch-limit metadata is
corrected to 100, matching the script and the reproduced run; the original scores and timing
are preserved.

**Help-centre retrieval (Milestone 2, Task 9).** Each BANKING77 validation message (1,003, the
same split as above) is a query against the 107 help-centre articles. A query counts as a hit
when one of its intent's outline articles is in the top k. One vector per article
(title + body), `ibm-granite/granite-embedding-small-english-r2` in float32 on CPU, normalized,
FAISS search, top 10 per query. No tuning was done on these numbers.

| recall@1 | recall@3 | recall@5 | recall@10 | MRR@10 | Time |
|---|---|---|---|---|---|
| 0.707 | 0.878 | 0.922 | 0.962 | 0.799 | 22 s (CPU) |

Two runs give identical numbers. The right article is often present but not first (+17 points
from recall@1 to recall@3), and after 5 each extra article adds about a point or less. MRR@10
scores a gold article at position 6–10 as 1/6–1/10, so it depends on the search depth. The
weakest intents compete with a neighbouring article: `atm_support` (recall@1 0.11) mostly retrieves `card-acceptance`; `top_up_by_bank_transfer_charge` (0.18)
retrieves the general `transfer-fees`; `top_up_reverted` (0.20) splits between `failed-top-up`
and `pending-top-up`.

Full record, including recall@1 per intent and the hash of the article files:
`results/retrieval.json`. Script: `scripts/eval_retrieval.py`.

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

Requires [uv](https://docs.astral.sh/uv/) and Python 3.14; verification used Python 3.14.3,
NumPy 2.4.6 and PyTorch 2.14.0+cu130 from `uv.lock`. Reproducing the PyTorch GPU results
requires a CUDA-capable machine. From a fresh clone:

```bash
git clone https://github.com/Robwert0/supportpilot.git supportpilot-clean
cd supportpilot-clean
uv sync --frozen --python 3.14.3
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
uv run --frozen pytest
uv run --frozen python scripts/train_intent_numpy.py
uv run --frozen python scripts/train_intent_torch.py
uv run --frozen python scripts/profile_intent_torch.py
uv run --frozen python scripts/eval_retrieval.py
```

The first training run downloads BANKING77. The NumPy script writes its metrics and confusion
matrix to `results/`; the PyTorch script writes metrics to `results/` and its checkpoint to
`artifacts/`. The profiler exports its trace and prints operation tables. Numerical-library
thread counts are bounded to avoid oversubscription on small batches.

PyTorch scripts use CUDA when available and otherwise fall back to CPU. The model checkpoint
is saved separately from the results JSON; the profiler uses a fresh model and does not replace
that checkpoint. Both training scripts use seed 0. Training times depend on machine load and
are excluded from the reproducibility comparison. CPU fallback is useful for running the
code, but the recorded PyTorch results were verified on the GPU.

The default test command excludes GPU, slow and network tests. Run the core GPU checks with:

```bash
uv run --frozen pytest tests/env/test_gpu_env.py tests/intent/test_bag_torch.py -m gpu
```

Serving smoke tests need the optional `serve` dependency group. Imports remain at the top of
the test modules; `tests/env/conftest.py` excludes those modules from automatic collection when
bitsandbytes or vLLM is missing, so CPU tests work with the default environment.
The vLLM tests download models and are marked GPU, slow and network:

```bash
uv sync --frozen --group serve
uv run --frozen --group serve pytest tests/env/test_serving_env.py tests/env/test_teacher_env.py -m gpu
```

Teacher model (Milestone 2): `Qwen/Qwen3-VL-8B-Instruct-FP8` (Apache-2.0) runs in vLLM 0.34
with `gpu_memory_utilization=0.85`, `max_model_len=8192` and image/video inputs disabled
(`limit_mm_per_prompt` set to 0). `max_model_len` was raised from 4090 on 2026-12-11 so that
article prompts, which include the ~2,400-token bank facts sheet, fit with room for the reply.
Measured with `scripts/teacher_smoke.py` (one article request, default sampling):

| Measure | 2026-12-10, `max_model_len=4090` | 2026-12-11, `max_model_len=8192` |
|---|---|---|
| Weights in GPU memory | 8.89 GiB (vision encoder not loaded) | not re-measured |
| KV cache | 2.81 GiB, 20,450 tokens | 2.74 GiB, 19,968 tokens (2.44 full-length requests at once) |
| Peak GPU memory | about 14.8 of 15.9 GiB, including about 1.3 GiB used by Windows | about 14.3 of 15.9 GiB, including about 2.1 GiB used by Windows |
| Load time | 30.8 s (engine init 14.6 s) | 70.7 s (engine init 47.2 s, of which 25.0 s compilation after the config change) |
| Generation, one request | 86.6 tokens/s (about 690 tokens in 8.0 s) | 84.9 tokens/s (about 690 tokens in 8.1 s) |

Close other GPU programs on Windows first: with about 7 GiB already in use, vLLM cannot reserve
its 85% share and the teacher fails to load.

```bash
uv run --frozen --group serve python scripts/teacher_smoke.py
```

Project checks:

```bash
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv run --frozen mypy src
uv run --frozen pytest
```

## Reproduction verification

Verified on 2026-12-08 from a fresh clone, with a new virtual environment installed from
`uv.lock` using cached packages and BANKING77 data. Verification source: `4ceca6d`, which adds
the optional-serving-import fix to merged main. The default CPU suite passed 41 tests;
4 core GPU tests passed. Ruff lint/format checks and mypy over `src` passed.

Both models reproduced validation/test accuracy and macro-F1 exactly, and the NumPy test
confusion matrix matched exactly. All classification and ECE metrics matched to four decimal
places. NumPy validation ECE differed only at floating-point rounding precision; PyTorch
temperature and scaled ECE differed slightly with CPU thread settings. This verifies the
published rounded scores on this machine, rather than bitwise agreement across environments.
Full values, differences, versions and check results: `results/milestone1_reproduction.json`.

## Status

Milestone 1 (classic ML foundations): NumPy and PyTorch classifiers, temperature fitting and
a CPU/CUDA profiling run are implemented with recorded results and fresh-clone verification.
The latest temperature fit did not meet the ECE-improvement target; cross-entropy before and
after fitting is not yet logged. These remain documented limitations. The next development
stage is help-centre retrieval and evaluation.

Design: `docs/superpowers/specs/2026-11-23-supportpilot-design.md`;
plan: `docs/superpowers/plans/2026-11-23-supportpilot-milestone-1.md`.
