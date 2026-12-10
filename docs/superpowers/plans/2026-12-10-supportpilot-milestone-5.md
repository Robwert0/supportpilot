# SupportPilot Milestone 5 (stages 8–9) Plan

> **Status: draft, written ahead (2026-12-10).** Decisions marked **OPEN** are Robert's to research
> and choose; each has a research checklist. Before starting this milestone, re-read it against what
> Milestones 2–4 actually built and update it.
>
> **Coaching mode:** Robert writes all code under `src/`, `scripts/` and `tests/`, plus dependency
> changes. Claude explains concepts and reviews. No test code is given here.

**Goal:** A LangGraph support agent (classify → retrieve → draft → guard → handoff | respond) with
calibrated human handoff, checkpointed resume, retries and Bedrock fallback, traced in Langfuse, served
by FastAPI in Docker, and a README a stranger can reproduce from.

**Done when:**
- `results/agent_golden.json`: the agent end-to-end on the golden set, with handoff rate (overall and
  on sensitive tickets, which must be 100%), judge score on the answered tickets, guard block rate,
  fallback count, p50/p95 end-to-end latency.
- Graph tests (fake models) prove: sensitive → handoff, low confidence → handoff, local model error →
  fallback, crash → resume from checkpoint, PII in a draft → blocked.
- One real run's trace is visible in Langfuse (a screenshot or link in the README).
- `POST /reply` and `POST /resume/{thread_id}` work in the Docker image; the image builds in CI.
- README: architecture diagram, the full results table (M1–M5), exact reproduction commands, model
  card and data cards. A fresh clone reproduces the CPU parts (the M1 reproduction check, repeated).

**Spec:** goals 5 and 7 · **Roadmap:** §7 stages 8–9 · **Depends on:** M1 intent model
(`artifacts/intent_torch.pt` + temperature), M2 retriever/judge/golden set, M3 reply prompt builder,
M4 reply client and Bedrock client.

**Estimated pace:** ~15 working days at ~4 h/day.

## Decisions

| Decision | Choice | Research checklist |
|---|---|---|
| Intent classifier in the agent | M1 PyTorch embedding-bag + temperature scaling (spec) | Confirm the checkpoint holds the vocabulary and temperature, or what else must be saved; CPU inference time per message. |
| Handoff confidence threshold | **OPEN** | On the **validation** split: plot accuracy of answered tickets vs handoff rate as the threshold moves (a coverage–risk curve). Pick a target (e.g. ≥97% intent accuracy on answered tickets) and record the threshold and the curve. |
| Sensitive-intent list | `docs/eval/sensitive_intents.md` from M2 (fixed) | Load it from that file; don't duplicate it in code. |
| Groundedness guard method | **OPEN** | Reuse the M3 rule filter only (fast, deterministic) vs also an LLM check with the local judge (slower, catches paraphrased claims). Measure the latency cost on 20 tickets before deciding. |
| PII rules | **OPEN** | Which patterns: card numbers (with a Luhn check to cut false positives), IBAN / sort code + account number, email, phone. Look at the BANKING77 messages for what customers actually type. |
| Retry and fallback policy | **OPEN** | LangGraph `RetryPolicy` on the draft node vs retries inside the client (`tenacity`); how many attempts, which errors (timeouts, 5xx) are retried, when to fall back to Bedrock. |
| Checkpointer | SQLite (`langgraph-checkpoint-sqlite`) | Check the package has py3.14 support; sync vs async saver (matches the FastAPI choice below). |
| Langfuse hosting | **OPEN**: Langfuse Cloud free tier vs self-hosted with Docker Compose | Data is fictional and the repo is public, so Cloud is allowed; self-hosting needs Postgres + ClickHouse + Redis containers (RAM under WSL2's ~15 GB?). Keys go in `.env`, never committed. |
| FastAPI sync vs async | **OPEN** | The graph calls blocking clients (torch, vLLM HTTP, boto3). Async endpoints with blocking calls stall the event loop; read FastAPI's "async def vs def" page. |
| Docker image scope | **OPEN** | Agent API only (CPU, talks to vLLM over HTTP) vs including vLLM (huge CUDA image). The spec only needs the API image; vLLM stays a separate process/command. |
| Diagram tool | **OPEN** | Mermaid in the README (renders on GitHub, diffable) vs an image. |

## Global Constraints (carried over)

- Golden set: used to measure the finished agent once; the threshold and guard settings are chosen on
  validation, never on golden.
- One prompt builder (M3), one reply client (M4), one judge (M2): the agent imports them, never
  re-implements them.
- Graph tests use fake classifier, retriever, reply and Bedrock functions; no GPU, network or AWS in
  unit tests. Real end-to-end runs are `gpu`+`slow`.
- Secrets (Langfuse keys, AWS) only via env vars / `.env` (git-ignored); the container gets them at
  run time.
- Gate before every commit (as before). Commits: plain messages.

## Risks to test first

1. **Dependency fit:** `langgraph`, `langgraph-checkpoint-sqlite`, `langfuse` and `fastapi` on py3.14,
   next to the pinned stack. → Task 1.
2. **Interrupt + resume semantics** differ between LangGraph versions (`interrupt()` + `Command(resume=...)`
   vs older `interrupt_before`). A wrong mental model breaks both the handoff and the API's resume
   endpoint. → Task 1 builds a 2-node toy graph that interrupts, is killed, and resumes from SQLite.
3. **Latency stacking:** classify + retrieve + draft + (LLM guard) + retries may make p95 unacceptable.
   → measure per node from Task 6 onward (Langfuse spans make this visible).

## Review Focus

1. **Routing correctness:** sensitive always wins over confidence; the graph cannot reach `respond`
   from a sensitive intent by any path (test every edge).
2. **State shape:** a typed state (TypedDict or Pydantic) with explicit fields; nodes return partial
   updates; no hidden globals holding models.
3. **Idempotent resume:** resuming after a crash doesn't re-send a reply or call the model twice for a
   finished node.
4. **Failure paths are visible:** every fallback, retry, guard block and handoff is in the state and
   the trace, and counted in the results.
5. **API contract:** a handoff returns a clear status + `thread_id`; resume validates the human's
   decision; errors are typed HTTP responses, not 500s.

---

### Task 1: Agent-stack spike (risks 1 and 2)

**Files:** modify `pyproject.toml`, `uv.lock`; `scripts/graph_spike.py`; `tests/agent/test_spike.py`
(delete or fold in later)

**Do:** add `langgraph`, `langgraph-checkpoint-sqlite`, `langfuse`, `fastapi`, `uvicorn`, `httpx`
(for `TestClient`). Toy graph: `ask → (interrupt) → finish`, SQLite checkpointer on a temp file; run
to the interrupt, drop the graph object, rebuild it from the same file and resume with a decision.

**Tests:** the toy resume works across a fresh graph instance (contract).

**Commit:** `chore: add the agent stack and verify interrupt/resume`

### Task 2: Classifier service for the agent

**Files:** `src/supportpilot/agent/classify.py`, `tests/agent/test_classify.py`

**Interface:** `IntentClassifier.load(path) -> IntentClassifier`; `.predict(message) -> IntentPrediction`
(`intent: str`, `confidence: float` after temperature scaling).

**Tests:** loads the real artifact if present else skips (`slow`); with a tiny saved model:
probabilities sum to 1, temperature 1 vs fitted temperature changes confidence but not the argmax (invariant).

**Commit:** `feat: intent classifier for the agent`

### Task 3: Choose the handoff threshold

**Files:** `scripts/choose_threshold.py`, `results/handoff_threshold.json`, `docs/eval/handoff.md`

**Do:** on validation, compute answered-ticket accuracy and handoff rate per threshold; pick by the
target you set; write the curve data and the reasoning.

**Interface:** `coverage_risk_curve(confidences, correct, thresholds) -> list[tuple[float, float, float]]`.

**Tests:** **oracle:** 6-item hand example; invariant: handoff rate is non-decreasing in the threshold.

**Commit:** `feat: handoff threshold chosen on validation`

### Task 4: Guard

**Files:** `src/supportpilot/agent/guard.py`, `tests/agent/test_guard.py`

**Interface:** `check_draft(draft: str, articles: Sequence[Article]) -> GuardResult`
(`ok: bool`, `reasons: list[str]`); uses `find_unsupported_facts` (M3) + PII patterns (+ optional judge check).

**Tests:** **edge:** a valid card number (passes Luhn) is blocked, a random 16-digit string that fails Luhn
is handled as you decided; an email/phone in the draft is blocked; a clean grounded draft passes;
invented amount blocked (reuse M3 cases).

**Commit:** `feat: draft guard with PII and groundedness checks`

### Task 5: The graph

**Files:** `src/supportpilot/agent/state.py`, `src/supportpilot/agent/graph.py`, `tests/agent/test_graph.py`

**Interface:** `build_graph(deps: AgentDeps, checkpointer) -> CompiledGraph` where `AgentDeps` holds the
classifier, retriever, reply function, fallback reply function, guard, threshold and sensitive list —
all injectable so tests pass fakes.

**Routing:** classify → (sensitive or confidence < threshold) ? handoff : retrieve → draft → guard →
ok ? respond : handoff. Draft: local reply client with retries; on `ReplyError` after retries → Bedrock
fallback, `state.fallback_used = True`. Handoff uses `interrupt()` with a payload a human can act on
(ticket, intent, confidence, draft if any, reasons); the resumed decision is `approve` (send the draft),
`edit` (send the human's text) or `reply_manually`.

**Tests (fakes only):** sensitive → handoff even at confidence 0.99; low confidence → handoff; local
error → fallback called once and flagged; guard block → handoff with reasons; resume with `approve`
sends the draft; crash simulation: a node raises after the checkpoint, rebuild the graph, resume, and
earlier nodes are not called again (count calls on the fakes).

**Commit:** `feat: LangGraph support agent`

### Task 6: Langfuse tracing

**Files:** `src/supportpilot/agent/tracing.py`, `.env.example`, `docs/observability.md`

**Do:** wire the Langfuse LangChain/LangGraph callback handler; one trace per ticket with a span per
node; tag fallback/handoff/guard-block. Tracing must be off (no-op) when keys are absent, so tests and CI
run without Langfuse.

**Tests:** with no env keys, building the handler returns `None` / a no-op and the graph still runs (edge).

**Commit:** `feat: trace agent runs in Langfuse`

### Task 7: Agent evaluation on the golden set

**Files:** `scripts/eval_agent.py`, `results/agent_golden.json`, `README.md`

**Do:** run every golden ticket through the agent with an auto-human that records the handoff and
doesn't resume (so handoffs aren't scored as replies). Report the Done-when metrics; judge answered
replies with the M3 harness; log to MLflow; check one trace in Langfuse.

**Tests:** on fixture fakes: the metric aggregation matches a hand example (oracle); sensitive handoff
rate is computed only over sensitive tickets (contract).

**Commit:** `results: agent on the golden set`

---

### Task 8: FastAPI service

**Files:** `src/supportpilot/api/app.py`, `src/supportpilot/api/schemas.py`, `tests/api/test_app.py`

**Interface:** `POST /reply {message} -> {status: "answered"|"handoff", reply?, thread_id, intent, confidence, reasons?}`;
`POST /resume/{thread_id} {decision, text?} -> {status, reply}`; `GET /health`. The graph is built once at
startup from settings (env vars) and injected, so tests swap in fakes.

**Tests:** `TestClient` with a fake agent: answered path; handoff then resume path; resume with an unknown
thread id → 404; invalid body → 422; agent exception → 503 with a typed error body.

**Commit:** `feat: FastAPI service for the agent`

### Task 9: Docker image + CI build

**Files:** `Dockerfile`, `.dockerignore`, `.github/workflows/ci.yml` (add a build job)

**Do:** multi-stage build with uv (`uv sync --frozen --no-dev`, no `serve` group), CPU torch for the
classifier (check that the cu130 pin doesn't force the CUDA wheel into the image; decide how), non-root
user, `HEALTHCHECK`. CI builds the image and runs `/health` in a container.

**Commit:** `ci: build and smoke-test the API image`

### Task 10: README, cards and reproduction check

**Files:** `README.md`, `docs/model_card.md`, `docs/data/*.md` (complete), `results/milestone5_reproduction.json`

**Do:** architecture diagram (classify → retrieve → draft → guard → handoff/respond, plus vLLM, Bedrock
fallback, SQLite, Langfuse, MLflow); the full results table from M1–M5 with each row linking its results
file; exact commands per stage, marked CPU / GPU / AWS; model card (base model and licence, training
data, intended use, limitations, the self-preference caveat from M3); data cards complete. Then clone the
repo fresh into a temp folder and reproduce the CPU parts as M1 did; record the result.

**Commit:** `docs: architecture, results and reproduction`

### Task 11: Project wrap-up

**Do:** final Status section; devlog; draft CV lines (added only when "done when" is fully met):
- "Built a LangGraph support agent with calibrated human handoff, checkpointed resume, retries and model
  fallback, traced in Langfuse."
- "Shipped it as a FastAPI service in Docker with CI (lint, types, tests, regression gate, image build)."

Then check every CV fact against the spec's success list (goals 1–7) and the anti-goals.

**Commit:** `docs: milestone 5 results`

---

## Schedule (~4 h/day)

| Days | Tasks |
|---|---|
| 1 | Decision research, Task 1 |
| 2 | Tasks 2, 3 |
| 3 | Task 4 |
| 4–6 | Task 5 |
| 7 | Task 6 |
| 8–9 | Task 7 |
| 10 | Task 8 |
| 11–12 | Task 9 |
| 13–14 | Task 10 |
| 15 | Task 11 + buffer |

## Cut order if time slips

LLM-based groundedness check in the guard (keep the rules) → self-hosted Langfuse (use Cloud) →
`edit` resume decision (keep approve / reply manually) → CI image smoke run (keep the build).
**Never cut:** the handoff routing tests, checkpointed resume, the Bedrock fallback, the golden-set
agent run, the fresh-clone reproduction.
