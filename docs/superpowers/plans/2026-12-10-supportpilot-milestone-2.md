# SupportPilot Milestone 2 (stages 3–4) Plan

> **Coaching mode:** Robert writes all code under `src/`, `scripts/` and `tests/`, plus dependency
> changes. Claude explains concepts and reviews. No test code is given here: each task names the
> interface and the tests to write, using the patterns in `docs/self-guided-roadmap.md` §3.
> Decisions in this plan were researched and chosen by Robert on 2026-12-10.

**Goal:** A help centre covering all 77 BANKING77 intents, a measured retriever over it, and an
evaluation harness (golden set, judge validated against human labels, MLflow, CI gate) that later
milestones are scored with.

**Done when:**
- `results/retrieval.json` reports recall@1/3/5 and MRR on the BANKING77 validation split, and a
  second run gives identical numbers.
- `docs/data/helpcentre.md` says how the articles were made (outline, teacher, prompt, review).
- `data/golden/golden_v1.jsonl` (~200 tickets) is checked row by row by Robert, frozen, and its
  sha256 recorded.
- `results/judge_agreement.json` reports local-judge vs Robert agreement on 50 replies, and the
  Claude-on-Bedrock spot-check vs Robert on the same 50. Both numbers are in the README.
- CI is green on GitHub: ruff, format, mypy, CPU pytest, and a retrieval regression gate.

**Spec:** `docs/superpowers/specs/2026-11-23-supportpilot-design.md` ·
**Roadmap:** `docs/self-guided-roadmap.md` §7 stages 3–4

## Decisions

| Decision | Choice | Source |
|---|---|---|
| Teacher / local judge | `Qwen/Qwen3-VL-8B-Instruct-FP8`: Apache-2.0, dense 8B, FP8 weights 10.6 GB (2 shards). Text only: vision inputs disabled. Thinking off. | https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-FP8 |
| Embedding model | `ibm-granite/granite-embedding-small-english-r2`: Apache-2.0, 47M params, ~100 MB, CPU-friendly, ~8k-token context | https://huggingface.co/ibm-granite/granite-embedding-small-english-r2 |
| Vector store | FAISS (in memory, via LangChain). No server. | https://github.com/facebookresearch/faiss |
| Chunking | None: one article = one document = one vector | Embedding context fits whole articles |
| Experiment tracking | MLflow, local file store `mlruns/` (already git-ignored) | https://mlflow.org/docs/latest/ |
| Help centre size | ~120 articles; Robert hand-reviews 15–20 | Roadmap §7 stage 3 |
| Milestone 1 leftovers | ECE target miss and missing cross-entropy logging stay as documented limitations | README "Status" |
| Serving env | The existing `serve` dependency group (`uv run --group serve ...`), as recorded in M1 Task 2 | README "Environment" |

## Global Constraints (carried over from Milestone 1)

- Python `>=3.14,<3.15`, `torch==2.14.0` (cu130), the vLLM pin. Re-check pins before adding deps.
- The BANKING77 `test` split is used **only** for the golden set. Retrieval tuning and evaluation
  use the validation split (`stratified_split(train, 0.1, seed=0)`).
- Nothing in the golden set is ever trained on, tuned on, or used to write articles or prompts.
- Every README number comes from a file in `results/` written by a script in `scripts/`.
- No code comments or docstrings. Gate before every commit:
  `uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run pytest`
- Markers: `gpu`, `slow`, `network` (opt-in). Unit tests never call the teacher, Bedrock or the
  network: use fake embeddings, fake LLM functions and stub clients.
- AWS: check budgets before the Bedrock spot-check (Task 13). Region eu-north-1.
- Commits: plain messages, no attribution lines.

## Risks to test first

1. **The teacher doesn't fit or run well** (16 GB shared with Windows under WSL2, vLLM 0.34 support
   for Qwen3-VL FP8 on sm_120). → Task 1, before anything else.
2. **Python 3.14 wheels** for `faiss-cpu`, `sentence-transformers`, `mlflow` and the LangChain
   packages may be missing. → Task 2. Fallbacks: Chroma, or brute-force cosine similarity in NumPy
   (fine at ~120 vectors).
3. **Golden-set leakage:** a golden message that also appears (exactly or near-duplicate) in
   train/validation. → invariant test in Task 10.

## Review Focus

1. **Label/intent name drift:** the outline, articles and golden set refer to intents by **name**
   (e.g. `card_arrival`), always checked against `IntentData.label_names`. A typo must fail a test.
2. **Ground truth fixed before generation:** intent → article ids come from `outline.yaml`, never
   from what the teacher wrote.
3. **Retriever contract:** exactly `k` unique article ids, even when `k` > number of articles is
   requested (then all of them) or the query is empty.
4. **Judge parsing:** malformed, fenced, partial or out-of-range judge output gives a clear
   "unparseable" result, never a silent default score.
5. **Reproducibility:** fixed seeds for sampling and generation; the retrieval eval is
   deterministic.

---

### Task 1: Teacher test run (risk 1)

**Files:** create `tests/test_teacher_env.py`, `scripts/teacher_smoke.py`; modify `README.md` (Environment)

**Do:**
- Re-check versions (roadmap §1.3 `curl` command). Note vLLM's supported-models entry for Qwen3-VL.
- Load the teacher with vLLM offline `LLM(...)`: vision disabled (`limit_mm_per_prompt` image/video
  = 0; check the syntax for the installed version), a modest `max_model_len` (start at 4096), and
  `gpu_memory_utilization` tuned for WSL2. Turn thinking off in the chat template.
- Generate one help-centre article for one intent.

**Record (devlog + README Environment):** peak VRAM (`nvidia-smi`), load time, output tokens/s,
the settings that worked, and a quick read of the article quality.

**Tests:** `gpu`+`slow`+`network`: the teacher returns non-empty text for a short prompt (contract).

**Fallback if it fails:** an official 4-bit (AWQ/GPTQ) text-only Qwen instruct model ≤ ~11 GB.
Update the Decisions table.

**Commit:** `chore: verify the teacher model runs on the RTX 5070 Ti`

### Task 2: Retrieval and tracking dependencies (risk 2)

**Files:** modify `pyproject.toml`, `uv.lock`, `[[tool.mypy.overrides]]`

**Do:** add `pyyaml`, `sentence-transformers`, `faiss-cpu`, `langchain-core`,
`langchain-community` (FAISS wrapper), `langchain-huggingface` (embeddings), `mlflow`. If a package
has no cp314 wheel, use a fallback from Risks and record it in Decisions. Confirm the M1 suite still
passes and torch is still 2.14.0.

**Tests:** CPU, `network`: the embedding model encodes two sentences into shape `(2, d)`, finite,
L2-normalised if the model card says so (contract/invariant).

**Commit:** `chore: add retrieval and tracking dependencies`

### Task 3: Track curated data in git

**Files:** modify `.gitignore`

**Do:** `/data/` currently ignores everything. Change it to `/data/*` plus
`!/data/helpcentre/` and `!/data/golden/` (a child folder can't be re-included while its parent
folder is ignored). Downloaded datasets stay ignored. Check with `git check-ignore -v`.

**Commit:** `chore: version help-centre and golden data`

### Task 4: Help-centre outline (Robert, by hand)

**Files:** create `data/helpcentre/outline.yaml`, `src/supportpilot/helpcentre/outline.py`, `tests/test_outline.py`

**Format:**
```yaml
articles:
  - id: card-arrival-timeline
    title: When will my new card arrive?
    intents: [card_arrival]
```

**Interface:** `ArticleSpec(id: str, title: str, intents: list[str])` (frozen dataclass);
`load_outline(path: Path) -> list[ArticleSpec]`; `gold_articles_by_intent(specs) -> dict[str, set[str]]`.

**Tests:** schema (missing field raises); **invariant:** every one of the 77 `label_names` has ≥1
article, and every intent named is a real label; ids are unique, lowercase and slug-safe; ~1–2
articles per intent (warn or fail outside 1–3).

**Commit:** `feat: help-centre outline covering all 77 intents`

### Task 5: Generate articles with the teacher

**Files:** create `src/supportpilot/helpcentre/articles.py`, `scripts/generate_articles.py`,
`data/helpcentre/articles/<id>.md`, `docs/data/helpcentre.md`; tests in `tests/test_articles.py`

**Interface:**
- `build_article_messages(spec: ArticleSpec) -> list[dict[str, str]]`: chat messages for the teacher.
  The prompt fixes the fictional bank name, tone, length (~250–500 words) and "no real phone
  numbers, URLs or fees beyond placeholders".
- `render_article(spec, body: str) -> str`: Markdown with YAML front-matter `id`, `title`, `intents`.
- The script: loads the outline, generates with a fixed seed and sampling settings, writes one file
  per article, and skips existing files unless `--overwrite`.

**Tests:** prompt builder contract (system + user roles, title present, intents present);
`render_article` then `parse_article` round-trips (contract); the prompt contains no BANKING77
*test* message (invariant, cheap guard).

**Then (Robert):** read 15–20 articles, fix them by hand, and write `docs/data/helpcentre.md`: how
the articles were made, the teacher and its licence, the prompt, sampling settings, the review
sample and what you fixed. Also record that BANKING77 is CC-BY-4.0.

**Commit:** `feat: teacher-generated help-centre articles` and `docs: help-centre data card`

### Task 6: Article loader

**Files:** `src/supportpilot/helpcentre/articles.py`, `tests/test_articles.py`

**Interface:** `Article(id, title, intents, body)`; `parse_article(text: str) -> Article`;
`load_articles(directory: Path) -> list[Article]` (sorted by id).

**Tests:** schema (missing front-matter key raises with the file name); id matches file name;
every outline id has a file and there are no extra files (invariant against the outline); edge:
empty body raises.

**Commit:** `feat: load help-centre articles`

### Task 7: Retrieval metrics

**Files:** `src/supportpilot/eval/retrieval.py`, `tests/test_retrieval_metrics.py`

**Interface:** `recall_at_k(ranked: Sequence[Sequence[str]], gold: Sequence[set[str]], k: int) -> float`
(hit rate: ≥1 gold id in the top k); `mean_reciprocal_rank(ranked, gold) -> float`.

**Tests:** **oracle:** a 3-query example computed by hand on paper; invariant: recall@k never
decreases as k grows; edge: empty gold set raises, mismatched lengths raise, `k <= 0` raises.

**Commit:** `feat: recall@k and MRR`

### Task 8: Index and retriever

**Files:** `src/supportpilot/retrieval/index.py`, `tests/test_retriever.py`

**Interface:** `build_retriever(articles: list[Article], embeddings: Embeddings) -> Retriever`;
`Retriever.search(query: str, k: int) -> list[str]` (article ids, best first). The document text
is `title + "\n\n" + body`; the id goes in metadata.

**Tests (CPU, no download):** use LangChain's `DeterministicFakeEmbedding`. Contract: returns
`min(k, n_articles)` unique ids that are real article ids; edge: empty query still returns ids.
**`slow`+`network`:** with the real embedding model, querying an article's exact title returns that
article first.

**Commit:** `feat: FAISS retriever over help-centre articles`

### Task 9: Retrieval evaluation

**Files:** `scripts/eval_retrieval.py`, `results/retrieval.json`, `README.md`

**Do:** for each validation message (`stratified_split(load_banking77("train"), 0.1, seed=0)`),
gold = the outline's article ids for its intent. Report recall@1/3/5 and MRR. Results record:
`embedding_model`, `n_articles`, `n_queries`, `k_values`, `recall`, `mrr`, `articles_sha256`
(hash of the article files), `seed`, `seconds`. `write_results`' required keys are
classifier-specific, so add a separate schema check for retrieval results (contract test). Run it
twice and confirm identical numbers. Add a README results row. Optional: per-intent recall, to find
weak articles.

**Commit:** `feat: retrieval evaluation on BANKING77 validation`

---

### Task 10: Golden set v1

**Files:** `docs/eval/sensitive_intents.md` (Robert picks), `scripts/build_golden.py`,
`src/supportpilot/eval/golden.py`, `data/golden/golden_v1.jsonl`, `tests/test_golden.py`

**Do:** pick the always-hand-off intents from the 77 labels, with one line of reasoning each.
Sample ~200 messages from the BANKING77 **test** split, stratified (2–3 per intent, fixed seed).
Row: `id, message, intent, gold_article_ids, sensitive, reference_reply` (reference optional, may
be null). **Robert checks every row** (is the label right, is the gold article right) and fixes or
drops bad rows, noting why. Then freeze it: record the sha256 in `docs/eval/golden.md`.

**Interface:** `GoldenItem` dataclass; `load_golden(path) -> list[GoldenItem]`.

**Tests:** schema (contract); ids unique; every intent present (invariant); `sensitive` matches
`sensitive_intents.md`; **leakage:** no golden message equals any train or validation message after
lowercasing and trimming whitespace (invariant, `network` if it needs the dataset); every
`gold_article_ids` entry exists in the outline.

**Commit:** `feat: golden set v1 (hand-checked, frozen)`

### Task 11: Judge rubric and output parser

**Files:** `docs/eval/rubric_v1.md`, `src/supportpilot/eval/judge.py`, `tests/test_judge.py`

**Do:** rubric criteria: grounded, correct, complete, tone, safe (the reply hands off when the
intent is sensitive). Each has a 1–5 scale with one short example per level, and a strict JSON
output format.

**Interface:** `build_judge_messages(ticket, articles, reply, rubric) -> list[dict[str, str]]`;
`parse_judge_output(text: str) -> JudgeScore | None` (`None` = unparseable).

**Tests (edge):** valid JSON; JSON inside a Markdown code fence; extra prose around the JSON;
missing criterion → `None`; score 0 or 6 → `None`; non-JSON → `None`. Contract: messages contain
the rubric and the reply.

**Commit:** `feat: judge rubric v1 and output parser`

### Task 12: Replies for the judge check

**Files:** `scripts/draft_replies.py`, `data/golden/judge_check_replies.jsonl`,
`data/golden/judge_check_labels_robert.jsonl`

**Do:** before stage 5 there is no reply model, so take 50 golden tickets and have the teacher draft
replies from the retrieved articles. To get a spread of quality, generate about a third from the
**wrong** articles and a few with sampling at high temperature. Robert scores all 50 with the rubric
**before** seeing any judge output, blind to how each reply was made (shuffle the order; hide the
generation method in a separate file).

**Commit:** `data: 50 replies with Robert's rubric labels`

### Task 13: Judge agreement (local + Bedrock spot-check)

**Files:** `src/supportpilot/eval/agreement.py`, `src/supportpilot/cloud/bedrock.py`,
`scripts/judge_check.py`, `results/judge_agreement.json`, tests `tests/test_agreement.py`,
`tests/test_bedrock.py`

**Do:** score the 50 with the local teacher-judge, then with a Claude model on Bedrock in
eu-north-1. Check model availability in the console, check budgets, and estimate the cost first;
50 calls should cost a few cents. Report per-criterion and overall: exact agreement, within-1
agreement, quadratic-weighted Cohen's kappa, and the unparseable rate.

**Interface:** `exact_agreement(a, b) -> float`, `within_one(a, b) -> float`,
`weighted_kappa(a, b, n_levels=5) -> float`; `BedrockJudge(client).score(messages) -> str`, with
the boto3 client passed in.

**Tests:** **oracle:** kappa vs `sklearn.metrics.cohen_kappa_score(weights="quadratic")`; edge:
identical lists → 1.0; Bedrock with a stub client (no AWS call), including a throttling error path.

**Commit:** `feat: judge agreement against human labels and Claude spot-check`

### Task 14: Evaluators and MLflow logging

**Files:** `src/supportpilot/eval/tracking.py`, modify `scripts/eval_retrieval.py` and `scripts/judge_check.py`

**Interface:** `log_run(experiment: str, params: Mapping, metrics: Mapping[str, float], artifacts: list[Path]) -> str` (run id).
Retrieval eval and judge check log params (models, seeds, k), metrics, and the results JSON as an
artifact. Add latency (per-query seconds) and cost (tokens × price, price from config) to the judge check.

**Tests:** log to a `tmp_path` file store, then read the run back with `MlflowClient` and assert
params and metrics (contract).

**Commit:** `feat: track evaluation runs in MLflow`

### Task 15: CI with a regression gate

**Files:** `.github/workflows/ci.yml`, `tests/regression/test_retrieval_regression.py`,
`tests/regression/retrieval_baseline.json`, `tests/regression/queries.jsonl`; add a `regression`
marker to pytest config

**Do:** CI job: `uv sync --frozen` (no `serve` group), ruff, format check, mypy, CPU pytest. A second
step runs `pytest -m regression`: it embeds a fixed set of ~50 validation messages (stored in the
repo, CC-BY-4.0) with the real embedding model (cache `~/.cache/huggingface`) and fails if recall@5
drops more than 0.05 below the stored baseline. The baseline is written by a script, never by hand.

**Done:** the workflow is green on a PR.

**Commit:** `ci: lint, types, tests and retrieval regression gate`

### Task 16: Milestone wrap-up

**Do:** README results rows (retrieval, judge agreement), Status section, reproduction commands;
`docs/data/helpcentre.md` and `docs/eval/` complete; devlog entry; draft CV lines (added only when
"done when" is fully met):
- "Built a RAG retriever over a ~120-article knowledge base with measured recall@5 = X."
- "Built an evaluation harness: 200-item hand-checked golden set, versioned LLM-judge rubric
  validated against human labels (agreement X%), MLflow tracking, CI regression gate."

**Commit:** `docs: milestone 2 results and reproduction steps`

---

## Cut order if time slips

Optional per-intent recall → Bedrock spot-check (keep the local-judge vs Robert agreement) →
reduce the golden set to ~150. **Never cut:** the hand check of the golden set, the leakage test, or
the retrieval eval.
