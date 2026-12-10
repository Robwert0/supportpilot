# SupportPilot Milestone 3 (stages 5–6) Plan

> **Status: draft, written ahead (2026-12-10).** Decisions marked **OPEN** are Robert's to research
> and choose; each has a research checklist. Before starting this milestone, re-read it against what
> Milestone 2 actually built (interfaces, file names, judge and retriever behaviour) and update it.
>
> **Coaching mode:** Robert writes all code under `src/`, `scripts/` and `tests/`, plus dependency
> changes. Claude explains concepts and reviews. No test code is given here: each task names the
> interface and the tests to write, using the patterns in `docs/self-guided-roadmap.md` §3.

**Goal:** A small open-weight reply model, post-trained twice (LoRA SFT on grounded replies, then
DPO on preference pairs), with a reward model, all measured on the frozen golden set.

**Done when:**
- `results/sft.json` and `results/dpo.json` record training settings, data hashes and validation loss.
- `results/reward_model.json` reports held-out pairwise accuracy (held out **by ticket**, not by pair).
- `results/reply_models.json` has three rows on the golden set: base, SFT, SFT+DPO, each with
  judge score per criterion, a rule-based groundedness rate, unparseable rate and p50 latency.
- A Claude-on-Bedrock spot-check on a subset agrees in direction with the local judge (see risk 4).
- `docs/data/sft.md` and `docs/data/preferences.md` say how the data was made and filtered.

**Spec:** `docs/superpowers/specs/2026-11-23-supportpilot-design.md` goal 3 ·
**Roadmap:** `docs/self-guided-roadmap.md` §7 stages 5–6 · **Depends on:** Milestone 2 (retriever,
judge, golden set, MLflow helper).

**Estimated pace:** ~17 working days at ~4 h/day (see the schedule at the end).

## Decisions

| Decision | Choice | Research checklist |
|---|---|---|
| Base reply model | **OPEN** | Apache-2.0 (read the licence file, not only the card tag); instruct variant; ~1.5–3B; listed in vLLM's supported models **with LoRA support**; chat template has a system role; thinking mode can be switched off; bf16 weights + LoRA + optimizer state for DPO fit 16 GB at your sequence length (compute it, then confirm in Task 1). Compare 2–3 candidates in a table. |
| Training dependency group | **OPEN**: same env as `serve`, or a separate `train` group | Do `trl`, `peft`, `bitsandbytes` and the vLLM pin agree on one `transformers` version? Check each package's `pyproject`/metadata for py3.14 wheels and the torch 2.14 cu130 build. Roadmap §1.3 notes the `.venv-serve` fallback. |
| Full bf16 LoRA vs QLoRA (4-bit) | **OPEN** | Memory estimate for both at max sequence length (prompt + 2–3 articles + reply ≈ 1.5–2.5k tokens); QLoRA is slower but leaves room for DPO's longer batches. |
| SFT inputs: retrieved vs gold articles | **OPEN** | Retrieved top-k (realistic, teaches the model to ignore distractors) vs gold (clean targets). Read the M2 recall@3 first: if it's low, many retrieved sets lack the answer; decide what the target reply should do then. |
| Sensitive intents in SFT data | **OPEN** | Exclude them, or include them with a handoff-style target reply? Must agree with rubric v1's "safe" criterion and with how the M5 agent hands off. |
| Training set size | **OPEN** | From the teacher tokens/s measured in M2 Task 1: hours = N × avg reply tokens ÷ tokens/s. Pick N that fits one overnight run (likely 2–5k of the ~9k train messages, stratified by intent). |
| Pair ranking method | **OPEN**: pointwise rubric scores vs pairwise comparison with order swap | Read about position bias in LLM judges (MT-Bench paper §3); pointwise reuses the M2 parser; pairwise needs both orders to agree. |
| Reward model inputs/architecture | **OPEN** | Frozen embedding (the M2 embedding model) of `ticket + reply` (and articles?) → MLP vs a small fine-tuned encoder. Start with the cheapest one that beats a length-only baseline. |
| DPO reference model | **OPEN** | TRL docs "DPO with PEFT": the default reference = adapter disabled = **base**, not SFT. Options: merge the SFT adapter into the base and train a new adapter on top, or load the SFT adapter twice (`ref_adapter_name`). Check what your TRL version supports. |
| DPO β and learning rate | **OPEN** | TRL DPOTrainer docs; DPO paper §5. Sweep 2–3 β values on the **validation** pairs only. |

## Global Constraints (carried over)

- Golden set: never trained on, never used to choose a checkpoint, hyperparameter, prompt or filter
  threshold. Model selection uses `data/sft/val.jsonl` and held-out validation pairs only.
- Training data comes only from the open-weight teacher and your own models. **Claude is used only
  as a judge** (spot-check), never to write or rewrite training text.
- The teacher (≈10.6 GB) and training can't share 16 GB VRAM: generate, then free the GPU, then train.
  Every long job writes its output incrementally and can resume (skip ids already written).
- Fixed seeds for sampling, splitting and training; record them in every results file.
- Every README number comes from a file in `results/` written by a script in `scripts/`; every run
  is logged to MLflow via the M2 helper.
- Gate before every commit: `uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run pytest`.
- Unit tests never load a real model: tiny random models (`hf-internal-testing/tiny-random-*` or a
  hand-built 2-layer config) and fake generate functions. GPU runs are `gpu`+`slow`.
- AWS: check budgets before the Bedrock spot-check. Region eu-north-1. Commits: plain messages.

## Risks to test first

1. **The training stack doesn't install or run on py3.14 + torch 2.14 cu130 + sm_120**, or conflicts
   with the vLLM pin. → Task 1, before anything else.
2. **DPO doesn't fit 16 GB** at the needed sequence length (policy + reference forward passes,
   two completions per example). → Task 1 runs 10 DPO steps too, not only SFT.
3. **The teacher is too slow** for the planned data size. → Task 3 measures throughput on 50 items
   and sets N before the long run.
4. **Self-preference bias:** the local judge *is* the teacher, and SFT trains the model to write
   like the teacher. Judge scores for SFT may rise just from style. → Report the rule-based
   groundedness rate next to judge scores, and a Claude spot-check on ~40 golden replies per model.
5. **Pair leakage:** pairs from the same ticket in both train and held-out sets inflate reward model
   accuracy. → split by ticket id; invariant test.

## Review Focus

1. **Loss masking:** the loss covers only the assistant reply tokens. Verify on one real batch by
   decoding the tokens whose label ≠ -100.
2. **Chat template parity:** training, local eval and vLLM serving (M4) format prompts with the
   same template and the same system prompt. One function builds them.
3. **No invented facts:** the filter catches amounts, dates, phone numbers, URLs and account
   details that are not in the retrieved articles.
4. **Split hygiene:** train/val split by ticket; golden ids never in any `data/sft` or `data/prefs` file.
5. **Reference model in DPO** is the SFT model, verified by checking that the initial DPO loss is
   ≈ ln 2 (0.693) and the reward margins start at ≈ 0.

---

### Task 1: Training-stack spike (risks 1 and 2)

**Files:** modify `pyproject.toml`, `uv.lock`; create `scripts/train_spike.py`, `tests/env/test_train_env.py`

**Do:** add `trl`, `peft` (and `bitsandbytes` if QLoRA) to the chosen group. On the chosen base
model, with fake data of realistic length: 10 SFT steps, then 10 DPO steps with the reference model
set up the way you decided. Record peak VRAM (`torch.cuda.max_memory_allocated` and `nvidia-smi`),
steps/s and the settings that worked (batch size, gradient accumulation, gradient checkpointing,
max length) in the devlog and README Environment. Confirm the M1/M2 suite still passes and torch is
still 2.14.0.

**Tests:** `gpu`+`slow`: one SFT step on the real base runs and the loss is finite (contract).

**Fallback:** a smaller base model, QLoRA, a shorter max length, or the separate-env route.
Update Decisions.

**Commit:** `chore: verify LoRA SFT and DPO fit on the RTX 5070 Ti`

### Task 2: Reply prompt builder (shared by training, eval, serving, agent)

**Files:** `src/supportpilot/reply/prompt.py`, `tests/reply/test_prompt.py`

**Interface:** `build_reply_messages(ticket: str, articles: Sequence[Article]) -> list[dict[str, str]]`
(system prompt: fictional bank, answer only from the articles, say when the articles don't cover
it, never invent account facts); `SYSTEM_PROMPT_VERSION: str` recorded in every results file.

**Tests:** contract: system + user roles, each article's id and title appear, ticket appears;
edge: zero articles still builds a valid prompt; invariant: the order of articles is stable.

**Commit:** `feat: reply prompt builder`

### Task 3: Grounded-reply generation (teacher)

**Files:** `src/supportpilot/reply/generate.py`, `scripts/generate_sft_data.py`,
`data/sft/raw.jsonl` (git-ignored if large: decide), `tests/reply/test_generate.py`

**Do:** sample N train messages (stratified by intent, fixed seed) from the BANKING77 train part
**excluding the validation part used in M2**. For each: retrieve k articles (M2 retriever) → teacher
reply via the prompt builder. Write incrementally, resumable. First run 50 items, measure tokens/s and
estimate the full run's hours; then decide N and run it overnight.

**Row:** `id, message, intent, article_ids, reply, teacher_model, prompt_version, seed`.

**Tests:** with a fake generate function: resume skips ids already in the file (contract);
every row has the schema (contract); no message appears in the golden set (invariant).

**Commit:** `feat: generate grounded replies with the teacher`

### Task 4: Groundedness filter

**Files:** `src/supportpilot/reply/filters.py`, `tests/reply/test_filters.py`

**Interface:** `find_unsupported_facts(reply: str, articles: Sequence[Article]) -> list[str]`
(amounts, percentages, dates/durations, phone numbers, URLs, emails, card/account-like numbers
present in the reply but not in any article); `passes_filter(row, judge_score, threshold) -> bool`.

**Tests:** **edge:** a reply with an invented amount "£25" is rejected; the same amount present in the
article passes; "3–5 working days" vs "3-5 working days" normalise the same; a URL not in the
articles is rejected; empty reply rejected. Oracle: a hand-written list of 10 (reply, articles,
expected) cases.

**Commit:** `feat: rule-based groundedness filter`

### Task 5: Score, filter and split the SFT data

**Files:** `scripts/build_sft_dataset.py`, `data/sft/train.jsonl`, `data/sft/val.jsonl`,
`docs/data/sft.md`, `tests/reply/test_sft_dataset.py`

**Do:** judge every raw reply with the M2 local judge (rubric v1); keep rows that pass the rule filter
and the judge threshold (choose the threshold by reading ~30 borderline rows, **not** by golden
results). Split by ticket 90/10. Record counts at every step (raw → rule-pass → judge-pass), the
rejection reasons, and the data sha256. Robert reads 30 kept and 20 rejected rows and notes what he
sees in `docs/data/sft.md`.

**Tests:** invariant: no id in both train and val; invariant: no golden message in either; schema of
the chat-format rows (`messages` list ending in an assistant turn).

**Commit:** `feat: filtered SFT dataset` and `docs: SFT data card`

### Task 6: LoRA SFT training

**Files:** `src/supportpilot/reply/sft.py`, `scripts/train_sft.py`, `artifacts/sft_adapter/`
(git-ignored; upload to S3 with the M1 storage helper), `results/sft.json`, `tests/reply/test_sft.py`

**Do:** TRL SFT with PEFT LoRA (roadmap start values: r=16, alpha=32, lr 1e-4–2e-4, 1–3 epochs),
assistant-only loss, bf16, gradient checkpointing as Task 1 showed. Evaluate val loss each half
epoch; keep the best checkpoint by val loss. Log to MLflow. Results record: base model, adapter
config, data sha256, prompt version, epochs, best val loss, train time, peak VRAM.

**Tests:** `slow`: a tiny random model overfits 10 examples (loss falls by >50%) (tiny overfit);
contract: the label mask covers only assistant tokens on a hand-built example.

**Commit:** `feat: LoRA SFT of the reply model`

### Task 7: Reply evaluation harness

**Files:** `src/supportpilot/eval/replies.py`, `scripts/eval_replies.py`, `results/reply_models.json`,
`tests/eval/test_replies.py`

**Do:** generate golden-set replies (greedy, fixed max tokens) for a named model (base or base+adapter)
via vLLM offline; score with the local judge; compute rule-groundedness rate, unparseable rate,
p50/p95 generation latency. Append a row per model; log to MLflow. Sensitive golden tickets are
scored on "safe" as rubric v1 says. Then run base and SFT.

**Interface:** `ReplyModelResult` dataclass; `evaluate_replies(rows, judge_fn, generate_fn) -> ReplyModelResult`.

**Tests:** with fake generate/judge functions: aggregates per criterion match a hand example
(oracle); unparseable judge output counted, not scored (edge); results schema check (contract).

**Commit:** `feat: golden-set reply evaluation` then `results: base vs SFT`

---

### Task 8: Preference pairs

**Files:** `scripts/generate_pairs.py`, `src/supportpilot/reply/pairs.py`, `data/prefs/pairs.jsonl`,
`docs/data/preferences.md`, `tests/reply/test_pairs.py`

**Do:** for a fresh sample of train tickets (not the SFT ones, or decide and record why), sample 4
replies from the SFT model (temperature ~0.8, fixed seeds). Rank with the chosen method; build pairs
with a clear margin (choose the margin from the score distribution, recorded). Add rule-filter
failures as rejected replies (cheap, clear negatives) and record their share. Robert checks ~50
pairs blind (order shuffled) and records agreement with the ranking.

**Row:** `pair_id, ticket_id, prompt_messages, chosen, rejected, chosen_score, rejected_score, source`.

**Interface:** `make_pairs(candidates: list[ScoredReply], min_margin: float) -> list[Pair]`.

**Tests:** invariant: chosen ≠ rejected; invariant: chosen score − rejected score ≥ margin; edge:
all-tied candidates give no pairs; split by ticket (no ticket id in both train and held-out).

**Commit:** `feat: preference pairs from SFT samples` and `docs: preference data card`

### Task 9: Reward model

**Files:** `src/supportpilot/reward/model.py`, `src/supportpilot/reward/loss.py`,
`scripts/train_reward_model.py`, `results/reward_model.json`, `tests/reward/`

**Interface:** `pairwise_loss(r_chosen: Tensor, r_rejected: Tensor) -> Tensor` = mean of
`-log σ(r_chosen − r_rejected)` (use `logsigmoid` for stability); `RewardModel(nn.Module).forward(batch) -> Tensor` (one score per item);
`pairwise_accuracy(r_chosen, r_rejected) -> float`.

**Do:** train on train pairs, early-stop on held-out validation pairs, report held-out test pairs
accuracy plus two baselines: "longer reply wins" and "higher judge score wins" (the latter is the
ceiling-ish reference since the labels came from it). Log to MLflow.

**Tests:** **oracle:** loss for r_c=2, r_r=0 equals `log(1+e^-2)` ≈ 0.127; equal rewards give ln 2;
**tiny overfit:** learns "longer = better" on synthetic pairs to >95%; edge: huge margins don't
overflow (no inf/nan at ±100).

**Commit:** `feat: Bradley–Terry reward model`

### Task 10: DPO

**Files:** `src/supportpilot/reply/dpo.py`, `scripts/train_dpo.py`, `artifacts/dpo_adapter/`,
`results/dpo.json`, `tests/reply/test_dpo.py`

**Do:** TRL DPOTrainer from the SFT model, reference = SFT (as decided). First step: check the initial
loss ≈ 0.693 and margins ≈ 0 (proves the reference is right). Sweep 2–3 β on validation pairs;
pick by validation reward accuracy / margin, not golden. Log to MLflow. Record β, lr, steps,
data sha256, final validation reward accuracy.

**Tests:** `slow`: tiny random model, 5 pairs, DPO loss decreases (tiny overfit); contract: the pair
rows convert to the trainer's expected columns (`prompt`, `chosen`, `rejected`).

**Commit:** `feat: DPO on preference pairs`

### Task 11: Three-way comparison + Claude spot-check

**Files:** `scripts/eval_replies.py` (reuse), `scripts/spot_check_replies.py`, `results/reply_models.json`,
`results/reply_spot_check.json`, `README.md`

**Do:** add the SFT+DPO row. Spot-check: the same ~40 golden tickets × 3 models judged by Claude on
Bedrock with rubric v1 (estimate cost first; budgets checked). Report per model: Claude's mean
score, and whether the ranking of models matches the local judge's. If it doesn't, say so in the
README; that's a finding, not a failure.

**Optional (cut first):** best-of-4 with the reward model on the golden set: quality gained vs
latency added.

**Commit:** `results: base vs SFT vs SFT+DPO with Claude spot-check`

### Task 12: Milestone wrap-up

**Do:** README results table and Status; data cards complete; adapters uploaded to S3 with their
sha256 in `results/`; devlog; draft CV lines (added only when "done when" is fully met):
- "Fine-tuned a N-B open-weight model with LoRA (TRL/PEFT) on grounded support replies: judge score A → B on a held-out golden set."
- "Trained a reward model (pairwise acc X%) and aligned the model with DPO: judge score B → C."

**Commit:** `docs: milestone 3 results and reproduction steps`

---

## Schedule (~4 h/day)

| Days | Tasks |
|---|---|
| 1–2 | Base-model research, Task 1 spike |
| 3 | Tasks 2, 4 |
| 4–5 | Task 3 (50-item run, then overnight run) |
| 6 | Task 5 (incl. reading 50 rows) |
| 7–8 | Tasks 6, 7 (base vs SFT) |
| 9–10 | Task 8 (overnight sampling + 50-pair check) |
| 11–12 | Task 9 |
| 13–14 | Task 10 (+ β sweep) |
| 15 | Task 11 |
| 16–17 | Task 12 + buffer |

## Cut order if time slips

Best-of-4 reranking → β sweep (use one β from the docs) → reduce SFT data size → Claude spot-check
down to 20 tickets. **Never cut:** LoRA SFT, DPO, the golden-set comparison, the filter, the
by-ticket split.
