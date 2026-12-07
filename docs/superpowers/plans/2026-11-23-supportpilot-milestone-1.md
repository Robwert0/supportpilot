# SupportPilot Milestone 1 (stages 0–2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Coaching mode:** Robert writes every file under `src/` and `scripts/`. Claude writes the failing tests (given below), explains the concept before each task, and reviews Robert's code. No code comments or docstrings anywhere.

**Goal:** A verified GPU/ML environment, the BANKING77 data with a data card, AWS guardrails, and two intent classifiers trained from scratch (NumPy softmax regression, PyTorch embedding-bag) with metrics, calibration and a profiler run.

**Architecture:** One Python package `supportpilot` (src layout) managed by uv. Pure functions and small classes per file, NumPy/PyTorch code separated from data loading and scripts. Tests run on CPU by default; GPU, slow and network tests are opt-in markers.

**Tech Stack:** Python 3.14, uv, NumPy, PyTorch 2.14.0 (CUDA 13.0 build, the version vLLM 0.34 pins), Hugging Face `datasets`, boto3, pytest, moto, scikit-learn (test oracle only), ruff, mypy. Serving check only: vLLM, bitsandbytes.

**Spec:** `docs/superpowers/specs/2026-11-23-supportpilot-design.md`

## Global Constraints

- Python `>=3.14,<3.15` (vLLM 0.34 requires `<3.15`); `torch==2.14.0` from the CUDA 13.0 wheel index `https://download.pytorch.org/whl/cu130` (Blackwell `sm_120` support; matches vLLM's pin).
- GPU: RTX 5070 Ti, 16 GB VRAM, compute capability (12, 0); all training local.
- No code comments or docstrings. ruff + mypy (`strict = true`, `ignore_missing_imports` for ML libs) + pytest must pass before every commit.
- pytest markers: `gpu`, `slow`, `network`; default run excludes all three (`addopts = -m "not gpu and not slow and not network"`).
- The BANKING77 `test` split is never used for training or tuning; tuning uses a validation split carved from `train` (10%, stratified, seed 0). Test metrics are computed once per model, by the training script.
- AWS: budgets alarms at $2 / $5 / $10 exist before any paid call; least-privilege IAM user; no GPU instances.
- Every number in the README comes from a file in `results/` that a script in `scripts/` produced.
- Commits: plain messages, no Co-Authored-By or other attribution.

## Review Focus

1. **Empty or punctuation-only message** (`""`, `"???"`, `"🙂"`): TF-IDF gives a zero row and the bag model an empty bag; both models must still return a valid probability distribution (no NaN, sums to 1). Tests in Tasks 5, 6 and 8.
2. **Words never seen in training**: ignored by TF-IDF, mapped to `<unk>` by the bag model; never a KeyError. Tests in Tasks 5 and 8.
3. **Extreme logits**: softmax and cross-entropy must not overflow for logits around ±1e4. Test in Task 6.
4. **Label order drift**: label ids must mean the same intent everywhere; the saved results carry `label_names` (Task 7), and the split keeps the original ids. Test in Task 3.
5. **Reproducibility**: the same seed gives identical weights and metrics (anti-goal: unreproducible README numbers). Tests in Tasks 6 and 8; Task 7 runs the script twice.

---

### Task 1: Project skeleton and GPU check

**Files:**
- Create: `pyproject.toml`, `.python-version`, `src/supportpilot/__init__.py`, `scripts/check_gpu.py`, `README.md`
- Test: `tests/test_gpu_env.py`, `tests/__init__.py`

**Interfaces:**
- Produces: the `uv` environment every later task uses; markers `gpu`, `slow`, `network`.

- [ ] **Step 1: Create the project** with `uv init --package --name supportpilot --python 3.14`, add `torch==2.14.0` from `https://download.pytorch.org/whl/cu130` via `[tool.uv.sources]` + `[[tool.uv.index]]` (explicit index), add `numpy`, dev group `pytest ruff mypy scikit-learn`, ruff line length 100, mypy strict, pytest markers and `addopts` from Global Constraints.

- [ ] **Step 2: Write the failing GPU tests**

```python
import pytest
import torch

pytestmark = pytest.mark.gpu


def test_cuda_sees_the_blackwell_gpu() -> None:
    assert torch.cuda.is_available()
    assert torch.cuda.get_device_capability(0) >= (12, 0)


def test_torch_was_built_for_sm_120() -> None:
    assert "sm_120" in torch.cuda.get_arch_list()


def test_bf16_matmul_runs_on_gpu() -> None:
    a = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    assert torch.isfinite(a @ a).all()
```

- [ ] **Step 3: Run** `uv run pytest -m gpu tests/test_gpu_env.py -v` — expected: PASS if the cu130 wheel installed; if it FAILS with "no kernel image", the wheel is wrong: fix the index, never downgrade the GPU check.

- [ ] **Step 4: Write `scripts/check_gpu.py`** printing torch version, CUDA version, device name, capability and free VRAM (`torch.cuda.mem_get_info`).

- [ ] **Step 5: Verify** `uv run python scripts/check_gpu.py` shows `NVIDIA GeForce RTX 5070 Ti`, capability `(12, 0)`; `uv run pytest` (CPU default) passes with 0 tests failing; `uv run ruff check . && uv run mypy src`.

- [ ] **Step 6: Commit** `chore: project skeleton with CUDA 13 PyTorch and GPU check`

### Task 2: Serving stack check (vLLM, bitsandbytes)

**Files:**
- Modify: `pyproject.toml` (dependency group `serve`)
- Test: `tests/test_serving_env.py`

**Interfaces:**
- Produces: a decision recorded in `README.md` ("Environment"): vLLM and bitsandbytes either share the main env, or live in a second env `.venv-serve` created with `uv venv .venv-serve` because vLLM pins its own torch. Later milestones use whichever this task records.

- [ ] **Step 1: Write the failing tests**

```python
import pytest
import torch


@pytest.mark.gpu
def test_bitsandbytes_4bit_linear_runs() -> None:
    import bitsandbytes as bnb

    layer = bnb.nn.Linear4bit(64, 32, compute_dtype=torch.bfloat16).cuda()
    out = layer(torch.randn(4, 64, device="cuda", dtype=torch.bfloat16))
    assert out.shape == (4, 32)
    assert torch.isfinite(out).all()


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.network
def test_vllm_generates_text() -> None:
    from vllm import LLM, SamplingParams

    llm = LLM(model="Qwen/Qwen2.5-0.5B-Instruct", gpu_memory_utilization=0.5, max_model_len=512)
    out = llm.generate(["Say hello."], SamplingParams(max_tokens=8, temperature=0))
    assert out[0].outputs[0].text.strip()
```

- [ ] **Step 2: Run** `uv run --group serve pytest -m "gpu" tests/test_serving_env.py -v` — expected FAIL (not installed).
- [ ] **Step 3: Add** `vllm` and `bitsandbytes` to group `serve`; if resolution forces a torch that breaks Task 1's tests, create `.venv-serve` instead and record it.
- [ ] **Step 4: Run** both test files with `-m gpu` (and `slow network` for vLLM) — expected PASS. If vLLM cannot run on sm_120 under WSL at all: stop and report to Robert with the error; do not continue to Milestone 3 assumptions.
- [ ] **Step 5: Commit** `chore: verify vLLM and bitsandbytes on the RTX 5070 Ti`

### Task 3: BANKING77 data, split and data card

**Files:**
- Create: `src/supportpilot/data/__init__.py`, `src/supportpilot/data/banking77.py`, `docs/data/banking77.md`
- Test: `tests/test_banking77.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class IntentData: texts: list[str]; labels: np.ndarray` (int64, shape (n,)) `; label_names: list[str]`
  - `load_banking77(split: Literal["train", "test"]) -> IntentData` (Hugging Face `datasets`; network)
  - `stratified_split(data: IntentData, val_fraction: float, seed: int) -> tuple[IntentData, IntentData]` (train part, validation part; label ids and `label_names` unchanged)

- [ ] **Step 1: Verify the licence** on the BANKING77 dataset card (expected CC-BY-4.0) and the Hugging Face dataset id that serves it without a loading script; write `docs/data/banking77.md` (source URL, licence, citation, counts, intended use, "test split never used for training").

- [ ] **Step 2: Write the failing tests**

```python
import numpy as np
import pytest

from supportpilot.data.banking77 import IntentData, load_banking77, stratified_split


def toy() -> IntentData:
    texts = [f"msg {i}" for i in range(40)]
    labels = np.array([i % 4 for i in range(40)], dtype=np.int64)
    return IntentData(texts=texts, labels=labels, label_names=["a", "b", "c", "d"])


def test_split_keeps_every_class_in_both_parts() -> None:
    train, val = stratified_split(toy(), val_fraction=0.25, seed=0)
    assert set(train.labels.tolist()) == {0, 1, 2, 3}
    assert set(val.labels.tolist()) == {0, 1, 2, 3}
    assert len(val.texts) == 10


def test_split_has_no_overlap_and_loses_nothing() -> None:
    data = toy()
    train, val = stratified_split(data, val_fraction=0.25, seed=0)
    assert set(train.texts).isdisjoint(val.texts)
    assert sorted(train.texts + val.texts) == sorted(data.texts)


def test_split_keeps_label_meaning() -> None:
    data = toy()
    train, _ = stratified_split(data, val_fraction=0.25, seed=0)
    assert train.label_names == data.label_names
    for text, label in zip(train.texts, train.labels):
        assert data.labels[data.texts.index(text)] == label


def test_split_is_reproducible() -> None:
    a, _ = stratified_split(toy(), val_fraction=0.25, seed=0)
    b, _ = stratified_split(toy(), val_fraction=0.25, seed=0)
    assert a.texts == b.texts


@pytest.mark.network
def test_banking77_shapes() -> None:
    train, test = load_banking77("train"), load_banking77("test")
    assert (len(train.texts), len(test.texts)) == (10003, 3080)
    assert len(train.label_names) == 77
    assert train.label_names == test.label_names
```

- [ ] **Step 3: Run** `uv run pytest tests/test_banking77.py -v` — expected FAIL (module missing).
- [ ] **Step 4: Implement** `IntentData`, `load_banking77`, `stratified_split` (per class: shuffle indices with `np.random.default_rng(seed)`, take `round(n_c * val_fraction)` but at least 1 for validation when `n_c >= 2`).
- [ ] **Step 5: Run** `uv run pytest tests/test_banking77.py -v -m "network or not network"` — expected PASS.
- [ ] **Step 6: Commit** `feat: BANKING77 loader, stratified split and data card`

### Task 4: AWS guardrails and S3 storage

**Files:**
- Create: `docs/aws.md`, `infra/iam-policy.json`, `src/supportpilot/cloud/__init__.py`, `src/supportpilot/cloud/storage.py`
- Modify: `pyproject.toml` (`boto3`; dev `moto[s3]`, `boto3-stubs[s3]`)
- Test: `tests/test_storage.py`

**Interfaces:**
- Produces:
  - `upload_file(path: Path, bucket: str, key: str, client: S3Client | None = None) -> str` returning `s3://{bucket}/{key}`
  - `download_file(bucket: str, key: str, path: Path, client: S3Client | None = None) -> Path`
  - env var `SUPPORTPILOT_BUCKET` holds the bucket name.

- [ ] **Step 1: Robert does the console setup from `docs/aws.md`** (written by Claude): AWS Budgets with alerts at $2, $5, $10 to Robert's email; IAM user `supportpilot-dev` with only `infra/iam-policy.json` (S3 get/put/list on the one bucket; `bedrock:InvokeModel` on the chosen baseline model ARN); one S3 bucket with public access blocked; credentials in `~/.aws/credentials` profile `supportpilot`, never in the repo.
- [ ] **Step 2: Verify** `aws budgets describe-budgets --account-id <id> --profile supportpilot` lists 3 notifications and `aws s3 ls s3://$SUPPORTPILOT_BUCKET --profile supportpilot` succeeds.
- [ ] **Step 3: Write the failing tests**

```python
from pathlib import Path

import boto3
from moto import mock_aws

from supportpilot.cloud.storage import download_file, upload_file


@mock_aws
def test_upload_then_download_roundtrip(tmp_path: Path) -> None:
    client = boto3.client("s3", region_name="eu-central-1")
    client.create_bucket(
        Bucket="sp-test", CreateBucketConfiguration={"LocationConstraint": "eu-central-1"}
    )
    source = tmp_path / "a.json"
    source.write_text('{"ok": true}')

    uri = upload_file(source, "sp-test", "runs/a.json", client=client)
    target = download_file("sp-test", "runs/a.json", tmp_path / "b.json", client=client)

    assert uri == "s3://sp-test/runs/a.json"
    assert target.read_text() == '{"ok": true}'
```

- [ ] **Step 4: Run** — FAIL; **implement**; **run** — PASS.
- [ ] **Step 5: Commit** `feat: S3 storage helpers and AWS guardrail runbook`

### Task 5: TF-IDF features in NumPy

**Files:**
- Create: `src/supportpilot/features/__init__.py`, `src/supportpilot/features/tfidf.py`
- Test: `tests/test_tfidf.py`

**Interfaces:**
- Produces:
  - `tokenize(text: str) -> list[str]`: lowercase, tokens matching `[a-z0-9']+`
  - `class TfidfVectorizer(max_features: int | None = None, min_df: int = 1)` with `fit(texts: list[str]) -> TfidfVectorizer`, `transform(texts: list[str]) -> np.ndarray` (float32, shape (n, V), each non-zero row L2-normalized), attributes `vocabulary: dict[str, int]`, `idf: np.ndarray`
  - idf = `log((1 + n_docs) / (1 + df)) + 1`; term frequency = raw counts; vocabulary order = alphabetical; `max_features` keeps the terms with the highest total count (ties alphabetical).

- [ ] **Step 1: Write the failing tests** (scikit-learn is the oracle with the same settings)

```python
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer as SkTfidf

from supportpilot.features.tfidf import TfidfVectorizer, tokenize

CORPUS = ["My card was declined", "card not working", "Where is my new card?", "top up failed"]


def test_tokenize_lowercases_and_drops_punctuation() -> None:
    assert tokenize("Where is my NEW card?!") == ["where", "is", "my", "new", "card"]


def test_matches_scikit_learn() -> None:
    ours = TfidfVectorizer().fit(CORPUS).transform(CORPUS)
    sk = SkTfidf(token_pattern=r"[a-z0-9']+", lowercase=True).fit_transform(CORPUS).toarray()
    np.testing.assert_allclose(ours, sk, rtol=1e-5)


def test_unknown_words_are_ignored() -> None:
    vec = TfidfVectorizer().fit(CORPUS)
    np.testing.assert_allclose(vec.transform(["card zzzz"]), vec.transform(["card"]))


def test_empty_and_punctuation_only_give_zero_rows() -> None:
    vec = TfidfVectorizer().fit(CORPUS)
    rows = vec.transform(["", "???", "🙂"])
    assert rows.shape == (3, len(vec.vocabulary))
    assert not rows.any()


def test_rows_are_unit_length() -> None:
    rows = TfidfVectorizer().fit(CORPUS).transform(CORPUS)
    np.testing.assert_allclose(np.linalg.norm(rows, axis=1), 1.0, rtol=1e-6)


def test_max_features_keeps_most_frequent_terms() -> None:
    vec = TfidfVectorizer(max_features=2).fit(CORPUS)
    assert set(vec.vocabulary) == {"card", "my"}
```

- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat: NumPy TF-IDF vectorizer`

### Task 6: Softmax regression in NumPy and metrics

**Files:**
- Create: `src/supportpilot/intent/__init__.py`, `src/supportpilot/intent/softmax_numpy.py`, `src/supportpilot/eval/__init__.py`, `src/supportpilot/eval/metrics.py`
- Test: `tests/test_softmax_numpy.py`, `tests/test_metrics.py`

**Interfaces:**
- Produces:
  - `softmax(z: np.ndarray) -> np.ndarray` (row-wise, stable via max subtraction)
  - `class SoftmaxRegression(n_features: int, n_classes: int, l2: float = 1e-4, seed: int = 0)`: attributes `W` (n_features, n_classes) and `b` (n_classes,), both float64, `W` initialised with small random values from the seed, `b` zeros; `loss_and_grads(X, y) -> tuple[float, np.ndarray, np.ndarray]` (mean cross-entropy + `0.5 * l2 * sum(W**2)`, gradients for W and b); `fit(X, y, *, epochs: int, lr: float, batch_size: int) -> list[float]` (mini-batch SGD, per-epoch mean loss, shuffling from the seed); `predict_proba(X) -> np.ndarray`; `predict(X) -> np.ndarray`
  - metrics: `accuracy(y_true, y_pred) -> float`; `macro_f1(y_true, y_pred, n_classes: int) -> float` (classes with no true and no predicted examples are excluded from the average); `confusion_matrix(y_true, y_pred, n_classes: int) -> np.ndarray` (int64, rows = true); `expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float` (confidence = max prob, equal-width bins, weighted by bin size)

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np

from supportpilot.intent.softmax_numpy import SoftmaxRegression, softmax


def problem(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(20, 5)), rng.integers(0, 3, size=20)


def test_softmax_is_stable_for_extreme_logits() -> None:
    p = softmax(np.array([[1e4, -1e4, 0.0], [-1e4, -1e4, -1e4]]))
    assert np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(axis=1), 1.0)


def test_gradients_match_numerical_gradients() -> None:
    X, y = problem()
    model = SoftmaxRegression(5, 3, l2=1e-2, seed=1)
    _, dW, db = model.loss_and_grads(X, y)
    eps = 1e-6
    for i, j in [(0, 0), (2, 1), (4, 2)]:
        model.W[i, j] += eps
        up, _, _ = model.loss_and_grads(X, y)
        model.W[i, j] -= 2 * eps
        down, _, _ = model.loss_and_grads(X, y)
        model.W[i, j] += eps
        assert abs((up - down) / (2 * eps) - dW[i, j]) < 1e-6
    model.b[0] += eps
    up, _, _ = model.loss_and_grads(X, y)
    model.b[0] -= 2 * eps
    down, _, _ = model.loss_and_grads(X, y)
    model.b[0] += eps
    assert abs((up - down) / (2 * eps) - db[0]) < 1e-6


def test_training_lowers_the_loss() -> None:
    X, y = problem()
    losses = SoftmaxRegression(5, 3, seed=0).fit(X, y, epochs=30, lr=0.5, batch_size=8)
    assert losses[-1] < losses[0]


def test_learns_separable_data() -> None:
    X = np.vstack([np.eye(3) * 5] * 10)
    y = np.tile(np.arange(3), 10)
    model = SoftmaxRegression(3, 3, seed=0)
    model.fit(X, y, epochs=50, lr=0.5, batch_size=10)
    assert (model.predict(X) == y).all()


def test_zero_row_gives_a_valid_distribution() -> None:
    model = SoftmaxRegression(5, 3, seed=0)
    p = model.predict_proba(np.zeros((1, 5)))
    assert np.isfinite(p).all() and np.isclose(p.sum(), 1.0)


def test_same_seed_same_weights() -> None:
    X, y = problem()
    a, b = SoftmaxRegression(5, 3, seed=3), SoftmaxRegression(5, 3, seed=3)
    a.fit(X, y, epochs=5, lr=0.1, batch_size=4)
    b.fit(X, y, epochs=5, lr=0.1, batch_size=4)
    np.testing.assert_array_equal(a.W, b.W)
```

```python
import numpy as np
from sklearn.metrics import f1_score

from supportpilot.eval.metrics import (
    accuracy,
    confusion_matrix,
    expected_calibration_error,
    macro_f1,
)

Y_TRUE = np.array([0, 0, 1, 1, 2, 2])
Y_PRED = np.array([0, 1, 1, 1, 2, 0])


def test_accuracy() -> None:
    assert accuracy(Y_TRUE, Y_PRED) == 4 / 6


def test_macro_f1_matches_scikit_learn() -> None:
    assert np.isclose(macro_f1(Y_TRUE, Y_PRED, 3), f1_score(Y_TRUE, Y_PRED, average="macro"))


def test_macro_f1_skips_classes_never_seen() -> None:
    assert np.isclose(macro_f1(Y_TRUE, Y_PRED, 5), macro_f1(Y_TRUE, Y_PRED, 3))


def test_confusion_matrix_rows_are_true_labels() -> None:
    cm = confusion_matrix(Y_TRUE, Y_PRED, 3)
    assert cm.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]


def test_ece_is_zero_when_confidence_matches_accuracy() -> None:
    probs = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert expected_calibration_error(probs, np.array([0, 1])) == 0.0


def test_ece_of_overconfident_wrong_predictions() -> None:
    probs = np.array([[0.9, 0.1], [0.9, 0.1]])
    assert np.isclose(expected_calibration_error(probs, np.array([1, 1])), 0.9)
```

- [ ] **Step 2: Run** — FAIL. **Step 3: Implement** (cross-entropy via log-softmax: `z - logsumexp(z)`). **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat: NumPy softmax regression with gradient check, and metrics`

### Task 7: Train and report the NumPy intent model

**Files:**
- Create: `scripts/train_intent_numpy.py`, `results/.gitkeep`
- Modify: `README.md` (Results table)
- Test: `tests/test_results_schema.py`

**Interfaces:**
- Consumes (as built in Tasks 3, 5, 6, checked against `main` on 2026-12-04):
  - `load_banking77(split) -> IntentData` with `texts: list[str]`, `labels: NDArray[int64]`, `label_names: list[str]` (77 names); `stratified_split(data, val_fraction, seed) -> (train_part, val_part)`
  - `TfidfVectorizer(max_features=None, min_df=1)`: `.fit(texts)`, `.transform(texts) -> float32 (n, V)` dense, rows L2-normalised. Known deviation: `max_features` ranks by document frequency, not total count.
  - `SoftmaxRegression(n_features, n_classes, l2=1e-4, seed=0)`: `.fit(x, y, *, epochs, lr, batch_size) -> list[float]` (mean loss per epoch), `.predict_proba(x)`, `.predict(x)`
  - `accuracy`, `macro_f1(..., n_classes)`, `confusion_matrix(..., n_classes) -> int64`, `expected_calibration_error(probs, y_true, n_bins=15)`
- Produces: `results/intent_numpy.json` with keys `model`, `seed`, `hyperparams`, `label_names`, `val` and `test` (each `{accuracy, macro_f1, ece}`), `train_seconds`; and `results/intent_numpy_confusion.npy`. Later tasks write the same schema.
- Shared helper: `src/supportpilot/eval/report.py`: `write_results(path: Path, record: dict[str, object]) -> None` and `REQUIRED_KEYS: frozenset[str]`.

- [ ] **Step 1: Write the failing schema test**

```python
import json
from pathlib import Path

import pytest

from supportpilot.eval.report import REQUIRED_KEYS, write_results


def test_write_results_requires_all_keys(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="test"):
        write_results(tmp_path / "r.json", {"model": "x"})


def test_write_results_roundtrip(tmp_path: Path) -> None:
    record = {key: 0 for key in REQUIRED_KEYS} | {"label_names": ["a"]}
    write_results(tmp_path / "r.json", record)
    assert json.loads((tmp_path / "r.json").read_text())["label_names"] == ["a"]
```

- [ ] **Step 2: Run** — FAIL; **implement** `report.py`; **run** — PASS.
- [ ] **Step 3: Write `scripts/train_intent_numpy.py`**: load train/test, split validation (10%, seed 0), fit TF-IDF on the train part only, tune `lr` and `l2` on validation (a small grid, at most 6 runs), retrain the best on the train part, evaluate validation and test once, write the results with `label_names`.
  Decisions filled in for this step (2026-12-04):
  - Vectorizer: `TfidfVectorizer(max_features=5000)` (the matrix is dense: about 9,000 × 5,000 float32 ≈ 180 MB; record the real vocabulary size in `hyperparams`).
  - Fixed training settings: `epochs=30`, `batch_size=64`, model `seed=0`.
  - Grid (6 runs): `lr ∈ {0.5, 2.0}` × `l2 ∈ {1e-5, 1e-4, 1e-3}`.
  - Selection: highest **validation macro-F1**; ties go to the smaller `l2`. The test split is not touched until the winner is fixed.
  - “Retrain the best” means: build a fresh model with the winning settings and the same seed, fit it on the train part, then evaluate. With the same seed this equals the grid run, which is a useful check.
  - Log the per-epoch loss of the winner: the first value should be close to `ln 77 ≈ 4.34` (the loss-at-init check from Task 6).
  - Write `results/intent_numpy.json` with `write_results`, and `results/intent_numpy_confusion.npy` from `confusion_matrix` on the test split.
  - Optional: if `SUPPORTPILOT_BUCKET` is set, upload both files with `upload_file` (Task 4) under `results/`.
- [ ] **Step 4: Run** `uv run python scripts/train_intent_numpy.py` — expected: test accuracy ≥ 0.80 (published TF-IDF + linear baselines on BANKING77 land in the mid-80s; much lower means a bug). Run it twice: identical metrics. If accuracy is far below 0.80, check in this order: loss at epoch 1 ≈ 4.34, loss falling, train-part accuracy (should be well above test), then the grid range of `lr`.
- [ ] **Step 5: Add the README results row** (model, val acc, test acc, macro-F1, ECE, train time) from the JSON.
- [ ] **Step 6: Commit** `feat: NumPy intent model results on BANKING77`

### Task 8: PyTorch embedding-bag intent model

**Files:**
- Create: `src/supportpilot/intent/bag_torch.py`
- Test: `tests/test_bag_torch.py`

**Interfaces:**
- Consumes: `tokenize` (Task 5).
- Produces:
  - `PAD, UNK = 0, 1`; `build_vocab(texts: list[str], min_freq: int = 2) -> dict[str, int]` (`<pad>`=0, `<unk>`=1, then alphabetical)
  - `encode(text: str, vocab: dict[str, int]) -> list[int]` (unknown → `UNK`; empty text → `[UNK]`)
  - `collate(batch: list[tuple[list[int], int]]) -> tuple[Tensor, Tensor, Tensor]` (flat ids, offsets, labels) for `nn.EmbeddingBag`
  - `class BagClassifier(nn.Module)(vocab_size: int, n_classes: int, dim: int = 128, dropout: float = 0.2)`; `forward(ids: Tensor, offsets: Tensor) -> Tensor` (logits (B, C)), `EmbeddingBag(mode="mean")` → dropout → linear
  - `set_seed(seed: int) -> None`; `train_epoch(model, loader, optimizer, device: torch.device) -> float`; `predict_logits(model, loader, device) -> tuple[Tensor, Tensor]` (logits, labels, both on CPU)

- [ ] **Step 1: Write the failing tests**

```python
import pytest
import torch
from torch.utils.data import DataLoader

from supportpilot.intent.bag_torch import (
    UNK,
    BagClassifier,
    build_vocab,
    collate,
    encode,
    predict_logits,
    set_seed,
    train_epoch,
)

TEXTS = ["card declined", "card not working", "top up failed", "top up pending"] * 8
LABELS = [0, 0, 1, 1] * 8


def batches(vocab: dict[str, int]) -> DataLoader[tuple[list[int], int]]:
    items = [(encode(t, vocab), y) for t, y in zip(TEXTS, LABELS)]
    return DataLoader(items, batch_size=8, shuffle=True, collate_fn=collate)


def test_unknown_and_empty_text_map_to_unk() -> None:
    vocab = build_vocab(TEXTS)
    assert encode("zzzz", vocab) == [UNK]
    assert encode("", vocab) == [UNK]
    assert encode("???", vocab) == [UNK]


def test_forward_gives_one_row_of_logits_per_message() -> None:
    vocab = build_vocab(TEXTS)
    ids, offsets, _ = collate([(encode("card declined", vocab), 0), (encode("", vocab), 1)])
    logits = BagClassifier(len(vocab), 2)(ids, offsets)
    assert logits.shape == (2, 2)
    assert torch.isfinite(logits).all()


def test_loss_goes_down_and_it_overfits_a_tiny_set() -> None:
    set_seed(0)
    vocab = build_vocab(TEXTS)
    model = BagClassifier(len(vocab), 2, dim=16, dropout=0.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    first = train_epoch(model, batches(vocab), optimizer, torch.device("cpu"))
    for _ in range(30):
        last = train_epoch(model, batches(vocab), optimizer, torch.device("cpu"))
    logits, labels = predict_logits(model, batches(vocab), torch.device("cpu"))
    assert last < first
    assert (logits.argmax(1) == labels).all()


def test_same_seed_same_result() -> None:
    def run() -> torch.Tensor:
        set_seed(0)
        vocab = build_vocab(TEXTS)
        model = BagClassifier(len(vocab), 2, dim=16)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
        train_epoch(model, batches(vocab), optimizer, torch.device("cpu"))
        return torch.cat([p.detach().flatten() for p in model.parameters()])

    torch.testing.assert_close(run(), run())


@pytest.mark.gpu
def test_trains_on_the_gpu() -> None:
    set_seed(0)
    vocab = build_vocab(TEXTS)
    model = BagClassifier(len(vocab), 2).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    assert train_epoch(model, batches(vocab), optimizer, torch.device("cuda")) > 0
```

- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** CPU tests, then `-m gpu` — PASS.
- [ ] **Step 5: Commit** `feat: PyTorch embedding-bag intent classifier`

### Task 9: Calibration, profiler and PyTorch results

**Files:**
- Create: `src/supportpilot/intent/calibration.py`, `scripts/train_intent_torch.py`, `scripts/profile_intent_torch.py`
- Modify: `README.md` (Results row, "Profiling" section)
- Test: `tests/test_calibration.py`

**Interfaces:**
- Consumes: Tasks 3, 6 (metrics), 7 (`write_results`), 8.
- Produces: `fit_temperature(logits: Tensor, labels: Tensor, max_iter: int = 200) -> float` (minimizes NLL of `logits / T` over `log T` with LBFGS; returns T > 0); `results/intent_torch.json` (schema of Task 7, plus `temperature`, and `ece` before and after scaling under `val.ece_raw` / `val.ece`); `results/profile_intent_torch.json` (Chrome trace) and the top-10 ops table in the README.

- [ ] **Step 1: Write the failing tests**

```python
import torch

from supportpilot.intent.calibration import fit_temperature


def overconfident() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    labels = torch.randint(0, 5, (2000,))
    logits = torch.randn(2000, 5)
    logits[torch.arange(2000), labels] += 1.0
    return logits * 8, labels


def test_overconfident_logits_get_a_temperature_above_one() -> None:
    logits, labels = overconfident()
    assert fit_temperature(logits, labels) > 1.5


def test_scaling_lowers_the_negative_log_likelihood() -> None:
    logits, labels = overconfident()
    t = fit_temperature(logits, labels)
    nll = torch.nn.functional.cross_entropy
    assert nll(logits / t, labels) < nll(logits, labels)


def test_temperature_does_not_change_predictions() -> None:
    logits, labels = overconfident()
    t = fit_temperature(logits, labels)
    assert torch.equal((logits / t).argmax(1), logits.argmax(1))
```

- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS.
- [ ] **Step 5: Write `scripts/train_intent_torch.py`**: same split as Task 7, vocab from the train part, train on GPU with early stopping on validation macro-F1 (patience 3), fit the temperature on validation logits, evaluate test once, write results. Expected: test accuracy ≥ 0.80, and validation ECE after scaling ≤ before.
- [ ] **Step 6: Write `scripts/profile_intent_torch.py`**: `torch.profiler.profile` (CPU + CUDA activities, `record_shapes=True`) over 20 training steps after 5 warm-up steps; export the Chrome trace; print `key_averages().table(sort_by="cuda_time_total", row_limit=10)`.
- [ ] **Step 7: Run both scripts**, add the README results row and the profiling summary (one paragraph: where the time goes, what you would change).
- [ ] **Step 8: Commit** `feat: PyTorch intent model with temperature scaling and profiler run`

### Task 10: Milestone wrap-up

**Files:**
- Modify: `README.md` (what Milestone 1 proves, how to reproduce: exact commands)

- [ ] **Step 1: Verify from a clean clone**: `uv sync`, `uv run pytest`, both training scripts reproduce the README numbers exactly (same seed).
- [ ] **Step 2: Draft the CV facts** (for `profile/facts.yaml` in jobhunt, added only after Robert confirms each line is true): NumPy softmax regression with hand-derived gradients verified by gradient check; PyTorch model trained on GPU with calibration (ECE before/after) and profiling; the real test numbers.
- [ ] **Step 3: Commit** `docs: milestone 1 results and reproduction steps`

---

## Later milestones (planned in detail when reached)

- **Milestone 2 (stages 3–4):** help centre outline (Robert) + articles from the open-weight teacher; LangChain retrieval + recall@k; golden set of ~200 tickets with schema from the spec; evaluators; local judge checked against hand labels and a Claude spot-check; MLflow; CI regression gate. Optional cuttable work: from-scratch transformer, fine-tuned pretrained encoder.
- **Milestone 3 (stages 5–6):** teacher-generated grounded replies; LoRA SFT; preference pairs; reward model; DPO; base vs SFT vs SFT+DPO on the golden set.
- **Milestone 4 (stages 7–8):** vLLM serving and load test; Bedrock comparison; AWS GPU cost estimate; LangGraph agent with human handoff, checkpointing, retries, Langfuse.
- **Milestone 5 (stage 9):** FastAPI, Docker, README results, model and data cards.
