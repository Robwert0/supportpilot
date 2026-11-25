# SupportPilot — self-guided roadmap (no AI required)

Date: 2026-11-25 · Companion to:
- the design: `docs/superpowers/specs/2026-11-23-supportpilot-design.md` (the **what** and **why**)
- Milestone 1 plan: `docs/superpowers/plans/2026-11-23-supportpilot-milestone-1.md` (the **how** for stages 0–2, tests included)

This file is the **how** for everything else, written so you can work with only the docs, a
search engine and your own head. It replaces the three things an AI coach did:

| The coach did | You do instead | Section |
|---|---|---|
| Wrote the failing tests | Write them yourself from 6 test patterns | §3 |
| Explained concepts | Read the named primary sources, in order | §5, §7 |
| Reviewed code / unblocked you | Self-review checklist + debugging procedure + human forums | §4, §6 |

---

## 1. Start today (stage 0, first evening)

### 1.1 Check the machine (WSL2)

```bash
nvidia-smi                       # must list the RTX 5070 Ti; driver lives on Windows, not in WSL
python3 --version; git --version
```

If `nvidia-smi` fails inside WSL: update the **Windows** NVIDIA driver, do *not* install a Linux
driver in WSL. Source: NVIDIA "CUDA on WSL User Guide" — https://docs.nvidia.com/cuda/wsl-user-guide/

### 1.2 Install the tools

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # uv: https://docs.astral.sh/uv/
uv python install 3.14
```

### 1.3 Create the package (Milestone 1, Task 1)

```bash
cd ~/supportpilot
uv init --package --name supportpilot --python 3.14
echo ".idea/" >> .gitignore
```

Edit `pyproject.toml` so it contains at least:

```toml
[project]
name = "supportpilot"
requires-python = ">=3.14,<3.15"
dependencies = ["numpy", "torch==2.14.0", "datasets"]

[dependency-groups]
dev = ["pytest", "ruff", "mypy", "scikit-learn"]

[tool.uv.sources]
torch = [{ index = "pytorch-cu130" }]

[[tool.uv.index]]
name = "pytorch-cu130"
url = "https://download.pytorch.org/whl/cu130"
explicit = true

[tool.ruff]
line-length = 100

[tool.mypy]
strict = true

[[tool.mypy.overrides]]
module = ["torch.*", "datasets.*", "sklearn.*", "vllm.*", "bitsandbytes.*"]
ignore_missing_imports = true

[tool.pytest.ini_options]
markers = ["gpu: needs CUDA", "slow: takes minutes", "network: downloads"]
addopts = '-m "not gpu and not slow and not network"'
```

```bash
uv sync
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_arch_list())"
```

You want `True` and `sm_120` in the list.

**Version check (done 2026-11-25 against PyPI and the PyTorch wheel index):**
- vLLM latest = 0.34.0, requires Python `>=3.11,<3.15` and pins `torch==2.14.0`, so keep
  `torch==2.14.0` even though torch 2.14.1 (cu130 index) and 2.15.0 (PyPI) exist. Upgrading torch
  breaks vLLM's pin.
- The cu130 index has `torch-2.14.0+cu130-cp314` for Linux x86_64.
- vLLM 0.34.0 also pins `transformers<5.23` while the latest is 5.24.1. Expect to need the separate
  `.venv-serve` env from Milestone 1 Task 2 if TRL/PEFT pull a newer transformers.
- BANKING77 licence on Hugging Face: CC-BY-4.0 (confirmed; still cite it in the data card).
- Current majors: LangChain 1.x, LangGraph 1.x, TRL 1.x, PEFT 0.22, MLflow 3.x. Tutorials from
  before 2025 often use the pre-1.0 LangChain API, so check the date on anything you read.

**Re-verify when you start each milestone**, because versions move:
- `curl -s https://pypi.org/pypi/vllm/json | python3 -c "import json,sys; i=json.load(sys.stdin)['info']; print(i['version'], i['requires_python'], [r for r in i['requires_dist'] if r.startswith('torch')])"`
- PyTorch install selector: https://pytorch.org/get-started/locally/
- uv + PyTorch guide: https://docs.astral.sh/uv/guides/integration/pytorch/
- vLLM install page (shows its pinned torch and Python range): https://docs.vllm.ai

### 1.4 Then follow Milestone 1 as written

Open the Milestone 1 plan and do Task 1 → Task 10 in order. Every task already has its failing
tests, so for each one: paste the test, run it, see it fail, write the code, see it pass, then
commit. Ignore the "For agentic workers" and "Claude writes…" lines; you do every step yourself.

---

## 2. The working loop (every task, every stage)

1. **Read** the stage goal (§7) and the "done when" list. Write in `docs/devlog.md` what you are
   about to do and what result you expect.
2. **Learn** the concept from the listed source *before* coding. Stop when you can explain it
   on paper in five sentences.
3. **Write the failing test** (§3). Run it and watch it fail for the *right* reason (an
   ImportError is fine at first; a wrong-assert failure is better).
4. **Implement** the smallest code that passes.
5. **Gate:** `uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run pytest`
6. **Self-review** (§4), then commit with a plain message (`feat: …`, `fix: …`, `docs: …`).
7. **Record**: one line in the devlog with the result and the number, if there is one.

Rule of thumb: if you are stuck for 45 minutes, switch to the debugging procedure in §6. If still
stuck after 2 hours, ask a human (§5.4) or cut scope (§8).

---

## 3. Writing tests without a coach

Milestones 2–5 have no tests written for you. Almost every useful ML/LLM test fits one of
these six patterns. For each new function, ask "which of these apply?" and write one test per
pattern that applies.

| # | Pattern | Question it answers | Example from Milestone 1 you can copy |
|---|---|---|---|
| 1 | **Oracle** | Does my version agree with a trusted library? | TF-IDF vs scikit-learn; macro-F1 vs `sklearn.metrics` |
| 2 | **Invariant** | What must always hold? | probabilities finite and sum to 1; temperature doesn't change argmax |
| 3 | **Tiny overfit** | Can the model learn at all? | loss goes down; 100% accuracy on 32 examples |
| 4 | **Edge input** | What about empty / unknown / huge input? | `""`, `"???"`, `"🙂"`, logits ±1e4 |
| 5 | **Reproducibility** | Same seed → same result? | identical weights after two seeded runs |
| 6 | **Contract / schema** | Is the output in the shape later code expects? | `write_results` requires all keys |

Extra patterns you'll need later:
- **Fake model** (stages 5–8): replace the LLM with a function returning a fixed string, so
  graph/agent logic is tested in milliseconds with no GPU. LangGraph nodes are plain functions,
  so you can call them directly.
- **Golden regression** (stage 4): run the evaluator on a fixed 20-item subset and fail if the
  score drops more than a threshold below a stored baseline.
- **Mocked cloud** (`moto` for S3; a stub client for Bedrock): never hit AWS in unit tests.

Mark anything that needs the GPU, downloads, or takes over ~10 s with `gpu` / `network` / `slow`.

---

## 4. Self-review checklist (in place of a code reviewer)

Run through this before every commit. Print it if needed.

- [ ] Gate (§2 step 5) is green.
- [ ] Did I touch the BANKING77 **test split** or the **golden set** for anything other than a
      final evaluation? (If yes: stop, that number is invalid.)
- [ ] Every number I'm about to put in the README comes from a file in `results/` written by a
      script in `scripts/`. Re-running the script gives the same number.
- [ ] Shapes, dtypes and devices are what I think (print them once).
- [ ] No secrets, AWS keys, `.env`, model weights or datasets staged (`git diff --cached --stat`).
- [ ] Names say what things are; no dead code; no comments (project convention).
- [ ] Could I explain every line in an interview? If not, go read the source until you can.

Once a week: read your own diff for the week (`git log -p --since=1.week`) as if it were a
stranger's PR. You'll catch more than you expect.

---

## 5. Where to look things up

### 5.1 Search order (fastest to slowest)

1. **Built-in docs, offline:** `uv run python -c "import torch; help(torch.nn.EmbeddingBag)"`
2. **The library's source:** `uv run python -c "import trl, os; print(os.path.dirname(trl.__file__))"`,
   then open the file. Library **tests** and **examples/** folders are often the best usage docs.
3. **Official docs** (list in §5.2). Use the docs search box; it beats web search for API names.
4. **Exact error in quotes** + library name in a web search, e.g. `"no kernel image is available" pytorch`.
5. **GitHub issues** of the library (search *closed* issues too; filter by recent). Release notes
   and `CHANGELOG` explain most "this used to work" errors.
6. **Papers** (§5.3) when you need the *why* and the original method rather than the API.
7. **Humans** (§5.4).

Keep offline docs: https://devdocs.io lets you download Python, NumPy, PyTorch and more for offline use.

### 5.2 Official documentation by topic

| Topic | Source |
|---|---|
| uv / ruff / mypy / pytest | https://docs.astral.sh/uv/ · https://docs.astral.sh/ruff/ · https://mypy.readthedocs.io · https://docs.pytest.org |
| NumPy | https://numpy.org/doc/stable/ |
| PyTorch API + tutorials | https://docs.pytorch.org/docs/stable/ · https://docs.pytorch.org/tutorials/ |
| PyTorch Profiler | https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html |
| Hugging Face datasets / transformers | https://huggingface.co/docs/datasets · https://huggingface.co/docs/transformers |
| PEFT (LoRA) / TRL (SFT, DPO, reward) | https://huggingface.co/docs/peft · https://huggingface.co/docs/trl |
| BANKING77 | https://huggingface.co/datasets/PolyAI/banking77 |
| Embeddings | https://sbert.net |
| LangChain / LangGraph | https://docs.langchain.com (LangGraph section: graphs, persistence/checkpointers, human-in-the-loop/interrupts) |
| Vector stores | FAISS https://github.com/facebookresearch/faiss · Chroma https://docs.trychroma.com |
| vLLM | https://docs.vllm.ai (OpenAI-compatible server, LoRA adapters, benchmarks) |
| Load testing | Locust https://docs.locust.io · k6 https://grafana.com/docs/k6/ |
| MLflow / Langfuse | https://mlflow.org/docs/latest/ · https://langfuse.com/docs |
| AWS | Budgets https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-managing-costs.html · IAM best practices https://docs.aws.amazon.com/IAM/latest/UserGuide/best-practices.html · Bedrock https://docs.aws.amazon.com/bedrock/ · boto3 https://docs.aws.amazon.com/boto3/latest/ · moto https://docs.getmoto.org |
| FastAPI / Docker / CI | https://fastapi.tiangolo.com · https://docs.docker.com · https://docs.github.com/actions |

### 5.3 Learning material (concepts, in the order you'll need them)

| Stage | Read / watch |
|---|---|
| 1 | Jurafsky & Martin, *Speech and Language Processing*, chapters on TF-IDF/vector semantics and logistic regression — https://web.stanford.edu/~jurafsky/slp3/ · CS231n notes "Linear classification" (softmax) and "Neural Networks 3" (gradient checks) — https://cs231n.github.io |
| 1–2 | Karpathy, *Neural Networks: Zero to Hero* (micrograd + makemore) — https://karpathy.ai/zero-to-hero.html · *Dive into Deep Learning* — https://d2l.ai |
| 2 | Karpathy, "A Recipe for Training Neural Networks" — http://karpathy.github.io/2019/04/25/recipe/ · Guo et al. 2017, "On Calibration of Modern Neural Networks" — arXiv:1706.04599 |
| 2 | Casanueva et al. 2020, BANKING77 paper — arXiv:2003.04807 (your baseline numbers) |
| 3 | Manning et al., *Introduction to Information Retrieval* (evaluation chapter: recall@k, MRR) — https://nlp.stanford.edu/IR-book/ · Lewis et al. 2020, RAG — arXiv:2005.11401 |
| 4 | Zheng et al. 2023, "Judging LLM-as-a-Judge" — arXiv:2306.05685 · Hamel Husain on evals — https://hamel.dev/blog/posts/evals/ · Eugene Yan, LLM patterns — https://eugeneyan.com/writing/llm-patterns/ |
| 5 | Hu et al. 2021, LoRA — arXiv:2106.09685 · Dettmers et al. 2023, QLoRA — arXiv:2305.14314 · Hugging Face LLM course — https://huggingface.co/learn/llm-course |
| 6 | Ouyang et al. 2022, InstructGPT (reward model section) — arXiv:2203.02155 · Rafailov et al. 2023, DPO — arXiv:2305.18290 · TRL docs for `RewardTrainer` / `DPOTrainer` |
| 7 | vLLM docs + Kwon et al. 2023, PagedAttention — arXiv:2309.06180 |
| 9 | Mitchell et al., Model Cards — arXiv:1810.03993 · Gebru et al., Datasheets for Datasets — arXiv:1803.09010 |
| Throughout | Chip Huyen, *Designing Machine Learning Systems* and *AI Engineering* (books) · Raschka, *Build a Large Language Model (From Scratch)* + https://github.com/rasbt/LLMs-from-scratch |

Find papers: https://arxiv.org (search by title), https://www.semanticscholar.org (who cites what).

### 5.4 Humans to ask

- PyTorch forum: https://discuss.pytorch.org
- Hugging Face forum: https://discuss.huggingface.co
- vLLM / LangChain / TRL: GitHub Discussions and issues on their repos
- Stack Overflow (tag the library)

How to ask so people answer: the minimal reproducing code (≤30 lines), the full traceback, the
versions (`uv pip list | grep -iE "torch|vllm|trl|peft|transformers"`), the GPU, the OS (WSL2),
and what you already tried. Writing this often solves the problem before you post it.

---

## 6. Debugging procedure (in place of asking an AI)

1. **Read the whole traceback from the bottom up.** The last line says *what*; the last frame
   in *your* code says *where*.
2. **Reproduce it small:** one script, tiny input, CPU if possible, fixed seed.
3. **Print the boring things:** `x.shape, x.dtype, x.device`, `len(...)`, the first 3 items.
4. **Bisect:** comment out half the pipeline / `git stash` / `git bisect` to find where it started.
5. **Check against known values:**
   - Loss at initialization ≈ `ln(77) ≈ 4.34` for 77 balanced classes. Much higher means the init
     or loss is wrong.
   - Can the model overfit 32 examples? If not, it's a bug, not a hyperparameter problem.
   - TF-IDF + linear model on BANKING77 should be in the mid-80s accuracy. Far lower is a bug.
6. **Search** (§5.1, steps 4–5).
7. **Write it down** in the devlog: symptom → cause → fix. You'll meet most bugs twice.

Common traps in this project:
- CUDA "no kernel image": wrong torch wheel (not cu130). Fix the index, don't downgrade.
- `CUDA out of memory` in stages 5–7: lower batch size, use gradient accumulation, gradient
  checkpointing, 4-bit loading (QLoRA), shorter `max_seq_length`; in vLLM lower
  `gpu_memory_utilization` / `max_model_len`. Note WSL2 also shares VRAM with Windows apps.
- vLLM and training libraries wanting different torch versions → a separate env (`.venv-serve`),
  as the Milestone 1 plan (Task 2) says.
- Label ids shifting between files → always save `label_names` with results.

---

## 7. Stage-by-stage guide

Each stage has a goal, what to learn first, the steps, a "done when" list and the CV line you
earn. Stages 0–2 are fully detailed in the Milestone 1 plan; here they are summarized.

### Stage 0 — Repo, GPU, data, AWS guardrails  *(M1 Tasks 1–4)*
- **Learn:** uv projects; pytest markers; AWS IAM least privilege; AWS Budgets.
- **Do:** §1 above; vLLM + bitsandbytes smoke test; BANKING77 loader + stratified split + data card
  (`docs/data/banking77.md`, licence checked on the dataset page); AWS Budgets at $2/$5/$10
  **before any paid call**; IAM user limited to one bucket + Bedrock invoke; S3 helpers tested with moto.
- **Done when:** GPU tests pass; `aws budgets describe-budgets` shows 3 alerts; the data card exists.

### Stage 1 — NumPy intent model  *(M1 Tasks 5–7)*
- **Learn:** TF-IDF; softmax; cross-entropy; derive ∂L/∂W = Xᵀ(P − Y)/n + λW **on paper**;
  numerical gradient check; log-sum-exp trick.
- **Done when:** gradient check test passes; test accuracy ≥ 0.80; two runs give identical numbers;
  README results row filled from `results/intent_numpy.json`.
- **CV:** "Implemented softmax regression from scratch in NumPy with hand-derived, gradient-checked
  gradients: X% accuracy on BANKING77 (77 intents)."

### Stage 2 — PyTorch model, calibration, profiler  *(M1 Tasks 8–10)*
- **Learn:** `nn.EmbeddingBag`, DataLoader + `collate_fn`, training loop, early stopping,
  ECE and temperature scaling, reading a profiler table.
- **Done when:** GPU training works; ECE after scaling ≤ before; profiler table and one paragraph
  of interpretation in README; clean-clone reproduction works.
- **CV:** "Trained a PyTorch intent classifier on GPU; calibrated it with temperature scaling
  (ECE A→B) and profiled training with the PyTorch Profiler."

> **Milestone 1 ends here.** Before starting Milestone 2, write its plan yourself (§9).

### Stage 3 — Help centre + RAG + retrieval eval
- **Learn:** embeddings, chunking, vector search, recall@k / MRR; LangChain document loaders,
  text splitters, retrievers.
- **Steps:**
  1. Write `data/helpcentre/outline.yaml` by hand: for each of the 77 intents, 1–2 article titles
     (≈80–150 articles total). Keep the intent → article ids mapping; it is your retrieval ground truth.
  2. Pick the **teacher model**: the largest Apache-2.0/MIT-licensed instruct model that fits 16 GB
     when quantized (browse https://huggingface.co/models, filter by licence; read the model card's
     licence and "intended use"). Record the choice and licence in `docs/data/helpcentre.md`.
  3. Generate articles locally with the teacher (vLLM offline `LLM.generate` or transformers).
     Save as Markdown with front-matter `id`, `title`, `intents`. Read a sample of ~15 and fix them by hand.
  4. Index with a sentence-transformers embedding model into FAISS or Chroma via LangChain.
  5. Eval: for each BANKING77 **validation** message, does a gold article appear in the top-k?
     Report recall@1/3/5 and MRR to `results/retrieval.json`.
- **Tests:** loader parses front-matter (schema); every intent has ≥1 article (invariant);
  recall@k function vs hand-computed tiny example (oracle); retriever returns k unique ids (contract).
- **Done when:** recall@5 reported and reproducible; the data card says how articles were made.
- **CV:** "Built a RAG retriever over a 1xx-article knowledge base with measured recall@5 = X."

### Stage 4 — Golden set, evaluators, judge check, MLflow, CI gate
- **Learn:** stratified sampling; LLM-as-judge and its biases (position, verbosity, self-preference);
  inter-rater agreement (accuracy, Cohen's kappa); MLflow tracking; GitHub Actions.
- **Steps:**
  1. Sample ~200 tickets from the BANKING77 **test** split, stratified by intent (≈2–3 per intent).
     Save as `data/golden/golden_v1.jsonl` with: `id, message, intent, gold_article_ids,
     sensitive, reference_reply?`. **Never train or tune on these.** Write down the sensitive-intent
     list (e.g. card stolen, compromised account, disputes) in `docs/eval/sensitive_intents.md`.
  2. Check every row by hand. This is slow, and it's what makes the set worth anything.
  3. Write the judge rubric `docs/eval/rubric_v1.md`: criteria (grounded, correct, complete,
     tone, safe), a 1–5 scale with an example per level, output format (JSON).
  4. Evaluators in `src/supportpilot/eval/`: intent acc/F1 (have), recall@k (have), judge score,
     latency, cost.
  5. Judge check: you label ~50 replies yourself first, *then* run the local judge; report agreement.
     Spot-check the same 50 with Claude via Bedrock (judging only, which the terms allow) and report agreement too.
  6. Log every run to MLflow (params, metrics, artifacts).
  7. CI: `.github/workflows/ci.yml` runs ruff, mypy, pytest (CPU), and a regression test on a
     small fixed subset that fails if a stored baseline drops more than a set threshold.
- **Tests:** judge output parser handles malformed JSON (edge); agreement function vs hand example
  (oracle); golden file schema (contract); no golden id appears in any training file (invariant).
- **Done when:** golden set v1 frozen and checked by you; judge agreement numbers in README; CI green on GitHub.
- **CV:** "Built an evaluation harness: 200-item hand-checked golden set, versioned LLM-judge rubric
  validated against human labels (agreement X%), MLflow tracking, CI regression gate."

### Stage 5 — Grounded replies + LoRA SFT
- **Learn:** chat templates; LoRA/QLoRA; TRL `SFTTrainer`; loss masking (train only on the reply
  tokens); overfitting signals in SFT.
- **Steps:**
  1. Choose the **base model** (Apache-2.0, ~1.5–3B instruct, served by vLLM). Record it.
  2. For BANKING77 **train** messages: retrieve articles (stage 3) → teacher writes a reply using
     only those articles → filter (judge score threshold + simple rules: no invented numbers/account
     facts). Save `data/sft/train.jsonl` and a validation split.
  3. Train LoRA with TRL + PEFT (start: r=16, alpha=32, lr 1e-4–2e-4, 1–3 epochs, bf16, 4-bit if
     needed). Log to MLflow.
  4. Evaluate base vs SFT on the golden set with your stage-4 evaluators.
- **Tests:** prompt builder output format (contract); data filter rejects a reply with an invented
  amount (edge); a 10-example training run lowers loss (tiny overfit, `slow`, `gpu`).
- **Done when:** base vs SFT row in README with judge score, groundedness and latency.
- **CV:** "Fine-tuned a N-B open-weight model with LoRA (TRL/PEFT) on grounded support replies:
  judge score A → B on a held-out golden set."

### Stage 6 — Preference pairs + reward model + DPO
- **Learn:** Bradley–Terry pairwise loss; reward model evaluation (pairwise accuracy); DPO loss
  and β; why DPO doesn't need a separate reward model at training time.
- **Steps:**
  1. Generate 2–4 replies per training ticket (SFT model, temperature > 0); rank with the local
     judge; keep pairs with a clear margin; check a sample of ~50 by hand.
  2. Reward model: small PyTorch scorer (e.g. pooled embeddings → linear) trained with
     `-log σ(r_chosen − r_rejected)`; report held-out pairwise accuracy.
  3. DPO with TRL `DPOTrainer` starting from the SFT adapter.
  4. Golden-set comparison: base vs SFT vs SFT+DPO. Optional: best-of-4 using the reward model
     (quality gained vs latency added).
- **Tests:** pairwise loss vs hand-computed value (oracle); reward model learns a toy rule
  "longer = better" on synthetic pairs (tiny overfit); pair file has chosen ≠ rejected (invariant).
- **Done when:** three-row comparison table; reward model accuracy reported.
- **CV:** "Trained a reward model (pairwise acc X%) and aligned the model with DPO: judge score B → C."

### Stage 7 — vLLM serving, load test, Bedrock comparison
- **Learn:** continuous batching, PagedAttention, KV cache; p50/p95 latency vs throughput;
  tokens/s; Bedrock pricing per input/output token.
- **Steps:**
  1. `vllm serve <base> --enable-lora --lora-modules supportpilot=<adapter_path>` (check exact
     flags in the vLLM docs for your version). Call it with the `openai` Python client.
  2. Load test with Locust or k6 at several concurrency levels; record req/s, p50/p95, tokens/s;
     watch `nvidia-smi dmon` for GPU utilization.
  3. Run the golden set through Bedrock (check budgets first!) and through your model; compare
     quality, latency and cost per 1,000 tickets.
  4. Estimate AWS GPU cost from the published on-demand price of a comparable instance;
     **label it as an estimate**.
- **Tests:** client wrapper with a stub HTTP server (fake model); cost calculator vs hand example (oracle).
- **Done when:** a serving results table with real numbers, and the Bedrock comparison.
- **CV:** "Served a LoRA-tuned model with vLLM (X req/s, p95 Y ms on one RTX 5070 Ti) and compared
  quality/latency/cost against a managed Bedrock model."

### Stage 8 — LangGraph agent
- **Learn:** LangGraph state, nodes, conditional edges; checkpointers (SQLite) and `interrupt`
  for human-in-the-loop; retries and fallbacks; Langfuse tracing.
- **Steps:** graph `classify → retrieve → draft → guard → (handoff | respond)`; guard checks:
  every claim grounded in retrieved text, no invented account facts, PII regex; low intent
  confidence (your calibrated probabilities from stage 2!) or sensitive intent → interrupt for a human;
  fallback to Bedrock if the local server errors; traces to Langfuse.
- **Tests (all with fake models):** sensitive intent always reaches handoff; low confidence reaches
  handoff; local-model exception → fallback called; a run resumes from its checkpoint after a
  simulated crash; PII in the draft is blocked.
- **Done when:** end-to-end run on the golden set with handoff rate and quality reported.
- **CV:** "Built a LangGraph support agent with calibrated human handoff, checkpointed resume,
  retries and model fallback, traced in Langfuse."

### Stage 9 — Service and write-up
- **Steps:** FastAPI `POST /reply` (and a resume endpoint for human decisions); Dockerfile;
  README with an architecture diagram, the full results table, exact reproduction commands;
  model card and data cards.
- **Tests:** FastAPI `TestClient` with the fake agent; Docker image builds in CI.
- **Done when:** a stranger can clone, read the README and reproduce the CPU parts.

---

## 8. Scope control

Cut in this order if time slips (from the design): fine-tuned pretrained encoder → from-scratch
transformer → best-of-4 reranking. **Never cut:** NumPy + PyTorch training, LoRA SFT, DPO,
vLLM serving, the LangGraph agent, the evals.

Suggested pace (part-time, ~10 h/week):

| Week | Stages |
|---|---|
| 1 | 0–1 |
| 2 | 2 |
| 3 | 3–4 |
| 4 | 5 |
| 5 | 6 |
| 6 | 7–8 |
| 7 | 9 + buffer |

Update your CV only when a stage's "done when" is fully met.

---

## 9. Writing the next milestone plan yourself

Before each milestone, copy this skeleton to `docs/plans/<date>-milestone-N.md` and fill it in.
It is the same structure as the Milestone 1 plan:

```markdown
# Milestone N (stages X–Y)

Goal: <one sentence>
Done when: <3–6 checkable bullets, with numbers>

## Decisions (with source links)
- Model / library / version chosen and why: ...

## Risks to test first
1. <the thing most likely to make the whole milestone fail, e.g. "DPO on 3B doesn't fit 16 GB">

### Task K: <name>
Files: create / modify / test
Interface: function signatures and file formats it produces
Tests (pattern from §3): ...
Steps: write test → fail → implement → pass → gate → commit "<message>"
```

Always put the **riskiest unknown first** as a tiny spike (e.g. "can I run a 10-step DPO on my GPU
at all?") before building anything on top of it. Milestone 1's Task 2 (vLLM smoke test) is an example.

---

## 10. Devlog template (`docs/devlog.md`)

```markdown
## 2026-11-26
- Goal today: M1 Task 3 (BANKING77 loader)
- Expected: 10003 train / 3080 test, 77 labels
- Result: ...
- Stuck on: ... → fixed by: ... (source: <link>)
- Next: ...
```

Write it every session. It's what you'll draw on in interviews, and it's how you pick up where you
left off after a break.
