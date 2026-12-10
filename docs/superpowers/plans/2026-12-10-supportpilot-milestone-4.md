# SupportPilot Milestone 4 (stage 7) Plan

> **Status: draft, written ahead (2026-12-10).** Decisions marked **OPEN** are Robert's to research
> and choose; each has a research checklist. Before starting this milestone, re-read it against what
> Milestones 2–3 actually built and update it.
>
> **Coaching mode:** Robert writes all code under `src/`, `scripts/` and `tests/`, plus dependency
> changes. Claude explains concepts and reviews. No test code is given here.
>
> **Note:** roadmap §7 stage 7 step 4 says "estimate AWS GPU cost". The 2026-12-02 spec amendment
> replaced that: the L4 column is **measured** on one `g6.xlarge`. This plan follows the amendment.

**Goal:** The post-trained reply model served with vLLM, load-tested on the local RTX 5070 Ti and on
one AWS `g6.xlarge` (L4), and compared with a managed Claude model on Bedrock for quality, latency
and cost per 1,000 tickets.

**Done when:**
- `results/serving_local.json` and `results/serving_l4.json`: req/s, p50/p95 latency, time to first
  token, output tokens/s and mean GPU utilization at each concurrency level, same load script and
  same prompts.
- `results/bedrock_golden.json`: the golden set through Bedrock, judged by the **same local judge**
  as the own models, with latency and cost from the token counts the API returned.
- `results/serving_comparison.json` and a README table with three measured columns (local 5070 Ti,
  AWS L4, Bedrock): judge score, groundedness rate, p50/p95 latency, cost per 1,000 tickets, each cost
  labelled with its formula and price source/date.
- The L4 session is logged in `docs/aws.md`: start/stop times, instance id, region/AZ, price per
  hour, and a check after terminating that no EBS volumes, snapshots or Elastic IPs remain.
- Total AWS spend for the milestone is under the $40 GPU cap (Cost Explorer screenshot or numbers in the devlog).

**Spec:** goal 4 + amendments 2026-12-02 · **Roadmap:** §7 stage 7 · **Depends on:** M3 adapters
(SFT, SFT+DPO), M2 judge + golden set, `docs/aws.md` guardrails.

**Estimated pace:** ~10 working days at ~4 h/day. The G and VT vCPU quota (4) in eu-north-1 was
approved on 2026-12-10 (`docs/aws.md`, account facts).

## Decisions

| Decision | Choice | Research checklist |
|---|---|---|
| Which adapter to serve | **OPEN**: SFT+DPO (default) or the best golden row from M3 | It must be chosen from M3 results that already exist, not tuned here. |
| Serve LoRA vs merged weights | **OPEN** | vLLM docs "LoRA adapters": `--enable-lora`, `--lora-modules`, `--max-lora-rank`; measure both if cheap; merged is usually faster, LoRA lets one server hold several adapters. Record what you serve. |
| Load-test tool | **OPEN**: `vllm bench serve`, Locust, or k6 | Does it report TTFT and per-token latency? Can it replay **your** prompts (golden-like tickets, not random tokens)? Same tool must run on the L4 box. |
| Concurrency levels and request count | **OPEN** | e.g. 1, 4, 16, 64; enough requests per level for a stable p95 (≥200). Warm-up excluded. |
| Prompts for the load test | **OPEN** | Must **not** be the golden set's replies used for quality. Use validation tickets + retrieved articles via the M3 prompt builder, so the input lengths are realistic. Fix and hash the file. |
| Bedrock baseline model | **OPEN** | Bedrock console in eu-north-1: which Claude models are offered, directly or through a cross-region inference profile (which regions does the profile route to? record it)? Price per 1M input/output tokens from the Bedrock pricing page, with the date. |
| L4 machine image | **OPEN** | AWS Deep Learning AMI (GPU) vs Ubuntu + driver install. The NVIDIA driver must support the CUDA 13.0 build of torch 2.14 (check the CUDA 13 minimum driver version). L4 is sm_89: confirm the vLLM wheel includes it. |
| How weights reach the instance | S3 (spec) | Instance profile role that can only read the bucket (a new least-privilege role, not the dev user's keys on the box). Base model from Hugging Face or a copy in S3: decide by download time and egress cost. |
| Local cost per 1,000 tickets | **OPEN** | Electricity only (measured GPU watts from `nvidia-smi` × time × your kWh price), labelled an estimate; or leave local cost out and say why. |

## Global Constraints (carried over)

- Golden set: quality is measured on it once per model; nothing is tuned on it. The load test uses
  its own prompt file.
- Same prompt builder (`build_reply_messages`, M3 Task 2), same system prompt version, same max output
  tokens and temperature for every column, including Bedrock.
- Quality is judged by the local judge for all three columns. Claude judging Claude would favour its
  own replies; record that reasoning in the README.
- Every cost number shows its formula, price and the date the price was read.
- AWS: before any paid call, check budgets in the console. Region eu-north-1. **On-demand only, no
  Spot.** Every GPU session ends with terminate + the leftovers check. Never leave an instance running
  overnight; set a CloudWatch alarm or `shutdown -h +240` on boot as a backstop.
- Unit tests never call vLLM, Bedrock or AWS: stub HTTP server, stub boto3 client, moto for S3.
- Gate before every commit (as M2/M3). Commits: plain messages.

## Risks to test first

1. ~~The GPU quota isn't granted in time.~~ Approved 2026-12-10.
2. **vLLM won't serve the base + adapter** (rank above the default `--max-lora-rank`, template
   mismatch, the model not supported with LoRA in this vLLM version). → Task 1, locally, before anything else.
3. **16 GB under WSL2 limits KV cache** so high concurrency just queues. That's a result, not a bug:
   record `gpu_memory_utilization`, `max_model_len` and the KV cache size vLLM reports at startup.
4. **The L4 session overruns** (driver/AMI problems eat the hours). → Task 6 rehearses the whole runbook
   with a dry run on a cheap CPU instance or locally in Docker first, and caps the session at 4 h.

## Review Focus

1. **Apples to apples:** same prompts, same max tokens, same temperature, same concurrency; the README
   says what differs (network hop to Bedrock, hardware).
2. **Latency definitions:** end-to-end vs TTFT, measured on the client; warm-up excluded; p95 needs
   enough samples.
3. **Cost arithmetic:** per-token for Bedrock (input and output priced separately); per-hour ÷ measured
   throughput for the L4 (and say at which concurrency). Oracle-tested.
4. **AWS hygiene:** no long-lived keys on the instance; the role is read-only on one bucket; terminate
   verified; costs checked a day later (billing lags).

---

### Task 1: Serve the adapter locally (risk 2)

**Files:** `scripts/serve_local.sh` (or a documented command in README), `tests/env/test_serving_env.py` (extend)

**Do:** `vllm serve <base> --enable-lora --lora-modules supportpilot=<adapter>` (check flags for the
installed version). Call it with the `openai` client using `model="supportpilot"`. Compare one reply
with the M3 offline-generation output for the same ticket (greedy): they should match or nearly
match; if not, find out why (template, special tokens, max tokens) before measuring anything.
Record startup log lines (KV cache size, max concurrency estimate) in the devlog.

**Tests:** `gpu`+`slow`: server answers `/v1/models` listing the adapter name (contract).

**Commit:** `chore: serve the LoRA adapter with vLLM`

### Task 2: Reply client wrapper

**Files:** `src/supportpilot/serving/client.py`, `tests/serving/test_client.py`

**Interface:** `ReplyClient(base_url, model, timeout).reply(messages) -> ReplyResult`
(`text`, `input_tokens`, `output_tokens`, `latency_s`, `ttft_s` if streaming). Raises a typed
`ReplyError` on HTTP errors and timeouts, so M5's fallback can catch it.

**Tests:** a stub HTTP server (pytest fixture) returning a canned OpenAI-format response: tokens and text
parsed (contract); 500 and timeout raise `ReplyError` (edge); no real network.

**Commit:** `feat: OpenAI-compatible reply client`

### Task 3: Cost calculator

**Files:** `src/supportpilot/serving/cost.py`, `config/prices.yaml` (price, unit, source URL, date read),
`tests/serving/test_cost.py`

**Interface:** `cost_per_1k_tickets_tokens(in_tokens: float, out_tokens: float, price_in_per_m: float, price_out_per_m: float) -> float`;
`cost_per_1k_tickets_hourly(price_per_hour: float, tickets_per_second: float) -> float`.

**Tests:** **oracle:** two hand-computed examples on paper; edge: zero throughput raises.

**Commit:** `feat: cost per 1,000 tickets`

### Task 4: Load test

**Files:** `scripts/load_test.py` (or tool config), `data/serving/load_prompts.jsonl` (+ sha256),
`src/supportpilot/serving/stats.py`, `results/serving_local.json`, `tests/serving/test_stats.py`

**Do:** build the prompt file from validation tickets. At each concurrency level: warm up, then send
the fixed requests; record client-side latencies; sample GPU utilization and memory once a second
(`nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv -l 1`) to a file and
summarise it. Results record vLLM version, flags, model, adapter sha256, prompt-file sha256.

**Interface:** `summarise_latencies(samples: Sequence[float]) -> dict[str, float]` (p50, p95, mean, n).

**Tests:** **oracle:** p50/p95 vs `numpy.percentile` on a fixed list, and a hand example;
edge: empty list raises.

**Commit:** `feat: vLLM load test` then `results: local serving benchmark`

### Task 5: Bedrock baseline on the golden set

**Files:** `src/supportpilot/cloud/bedrock.py` (extend the M2 client: a `reply` path next to the judge),
`scripts/eval_bedrock.py`, `results/bedrock_golden.json`, tests with a stub client

**Do:** check budgets; estimate cost from the golden set's token counts first (write the estimate
down, then compare with the actual). Same prompts and limits as the own models. Handle throttling
with retries and backoff; record retries. Judge with the local judge, reusing M3 Task 7's harness.

**Tests:** stub client: token usage parsed from the response (contract); throttling then success is
retried and counted (edge).

**Commit:** `feat: Bedrock baseline on the golden set`

### Task 6: L4 runbook + rehearsal

**Files:** `docs/aws.md` (new section "GPU benchmark session"), `infra/` (instance role policy JSON,
user-data/bootstrap script), `scripts/l4_bootstrap.sh`

**Do:** write the session runbook step by step: launch (AMI id, type, AZ, key pair, security group with
SSH from your IP only, instance profile), bootstrap (driver check, `uv sync --group serve`, weights from
S3), serve, run the **same** load script, copy results to S3, terminate, leftovers check. Rehearse
everything that doesn't need a GPU (role policy, S3 download, bootstrap script) with no GPU instance,
so the paid hours go only to measuring.

**Commit:** `docs: L4 benchmark runbook`

### Task 7: The L4 session (one planned 2–4 h block)

**Do:** check budgets → launch → bootstrap → `nvidia-smi` and the GPU env test → serve → load test at the
same concurrency levels → collect `results/serving_l4.json` → terminate → leftovers check → log times.
Next day: check the actual cost in Cost Explorer and record it.

**Commit:** `results: AWS L4 serving benchmark`

### Task 8: Comparison table

**Files:** `scripts/compare_serving.py`, `results/serving_comparison.json`, `README.md`

**Do:** merge the three sources into one table; every cost cell carries its formula. Write 3–5 sentences of
honest interpretation (e.g. where the local GPU wins/loses, what the Bedrock latency includes).

**Tests:** the script on fixture result files produces the expected rows (contract).

**Commit:** `results: local vs L4 vs Bedrock comparison`

### Task 9: Milestone wrap-up

**Do:** README Status and reproduction commands (local parts); devlog; draft CV line (added only when
"done when" is fully met):
- "Served a LoRA-tuned model with vLLM (X req/s, p95 Y ms on one RTX 5070 Ti; measured on an AWS L4 too)
  and compared quality/latency/cost against a managed Claude model on Bedrock."

Do **not** write "deployed on AWS GPU" (spec anti-goal); write "benchmarked on".

**Commit:** `docs: milestone 4 results`

---

## Schedule (~4 h/day)

| Days | Tasks |
|---|---|
| 1 | Decision research, Task 1 |
| 2 | Tasks 2, 3 |
| 3–4 | Task 4 |
| 5 | Task 5 |
| 6–7 | Task 6 |
| 8 | Task 7 (the paid session) |
| 9 | Task 8 (+ cost check from Cost Explorer) |
| 10 | Task 9 + buffer |

## Cut order if time slips

LoRA-vs-merged comparison → number of concurrency levels (keep 1 and one high level) → local
electricity cost. **Never cut:** the local benchmark, the Bedrock comparison, the measured L4 column
(if the quota is never granted, the README says so instead of estimating).
