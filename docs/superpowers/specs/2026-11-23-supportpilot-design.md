# SupportPilot — design

Date: 2026-11-23 · Owner: Robert · Status: for approval

## Intent and the why

Robert (backend/AI engineer, ~1 year full-time on an LLM product, strong in Python, FastAPI,
LLM APIs, Langfuse, LLM-as-judge evals, RAG, MCP) wants one portfolio project that proves the
ML-engineering skills AI job postings ask for and his CV cannot yet show. A review of postings
at Meta, NVIDIA, OpenAI and general AI-engineer roles (2026-11-23) shows the recurring asks:

- Python + hands-on PyTorch, training and profiling (Meta, NVIDIA)
- post-training: SFT, reward modeling, RLHF/DPO (Meta)
- serving with vLLM / SGLang, latency, throughput, GPU utilization (NVIDIA)
- evaluation: golden datasets, regression tests, LLM-as-judge, human labels; Langfuse/MLflow
- LangGraph (most named agent framework), LangChain, RAG and vector search
- production: reliability, observability, cost, human approval points (OpenAI Applied AI)
- cloud, mostly AWS (Bedrock, S3, IAM)

Success = every item above is backed by working, tested, reproducible code in one public repo,
with a results table of real numbers, so each becomes a true fact in Robert's CV facts. In
interviews Robert can explain every line, because he writes the code himself (coaching mode).

The story: "SupportPilot answers banking customer-support questions with a small open-weight
model I trained and served myself on my own GPU, and I measured it against a managed model on
quality, latency and cost."

## Goals

1. **Intent model from scratch.** Classify a customer message into one of 77 banking intents.
   - Stage A: NumPy softmax regression on TF-IDF features Robert builds himself, with
     hand-written gradients verified by a numerical gradient check.
   - Stage B: a PyTorch embedding-bag model trained from scratch; then (cuttable) a small
     transformer encoder from scratch and (cuttable) a fine-tuned small pretrained encoder.
   - Metrics: accuracy, macro-F1, confusion matrix, calibration (needed for the human-handoff
     threshold). Profile one training run with the PyTorch Profiler.
2. **Knowledge base + RAG.** A fictional bank's help centre covering all 77 intents (each intent
   maps to one or more articles by construction; ~80–150 short articles), indexed with
   LangChain and a vector store. Retrieval is evaluated on its own (recall@k against the
   golden question → article mapping).
3. **Reply model, post-trained.**
   - SFT with LoRA (PEFT/TRL) of a ~1.5–3B open-weight instruct model on grounded replies:
     input = ticket + retrieved articles, target = a reply that uses only those articles.
   - Reward model: a small PyTorch scorer trained on preference pairs (chosen vs rejected
     replies), reported as pairwise accuracy on held-out pairs; optionally used in the agent
     to pick the best of 4 drafts (cuttable), measured as quality gained vs latency added.
   - DPO on the same preference pairs. Compare base vs SFT vs SFT+DPO on the golden set.
4. **Serving.** vLLM (OpenAI-compatible server with the LoRA adapter) on Robert's GPU.
   Load-test it (requests/s, p50/p95 latency, tokens/s, GPU utilization). Compare with a
   managed model on Amazon Bedrock on the same golden set (quality, latency, cost per 1,000
   tickets). The same server and load test also run on one AWS `g6.xlarge` (NVIDIA L4, 24 GB)
   for a planned 2–4 h session, so the table has three measured columns: local 5070 Ti, AWS
   L4, Bedrock. L4 cost per 1,000 tickets = on-demand hourly price × measured hours. Weights
   reach the instance through S3.
5. **Agent.** A LangGraph graph: classify intent → retrieve → draft → guard (grounded in the
   retrieved articles, no invented account facts, PII check) → if confidence is low or the
   intent is sensitive, interrupt for a human (human-in-the-loop) → respond. Checkpointing so
   a run resumes after a crash or a human decision; retries, and fallback to Bedrock when the
   local model fails.
6. **Evaluation and tests.**
   - A golden test set of ~200 tickets, stratified by intent, checked by Robert by hand and
     never used for training. Each golden ticket holds: the message, its intent, the gold
     article ids, a sensitive/handoff flag, and an optional reference reply.
   - Evaluators: intent accuracy/F1, retrieval recall@k, reply quality and groundedness by
     LLM judge with a written, versioned rubric, latency, cost.
   - The judge itself is checked: a local open-weight judge does the bulk scoring; on ~50
     items its agreement with Robert's hand labels and with a Claude spot-check is reported.
   - MLflow for experiment tracking, Langfuse for agent traces.
   - pytest throughout (data checks, a loss-goes-down-on-a-tiny-batch test, gradient check,
     evaluator unit tests, graph tests with fake models).
   - CI (GitHub Actions) runs lint, types, unit tests and a cheap CPU-only regression subset;
     a quality drop beyond a threshold fails the build.
7. **Service.** FastAPI endpoint wrapping the agent, Docker image, README with architecture
   diagram and the results table, model and data cards.

## Non-goals

- Real customer or bank data; a real bank's brand.
- PPO-style RLHF, distributed or multi-GPU training, pretraining.
- Training on AWS, Kubernetes, autoscaling, a deployment kept running (the L4 instance exists
  only during the benchmark session).
- A polished frontend (a minimal demo page or CLI is enough).
- Beating state of the art; the point is a measured, honest comparison.

## Anti-goals (failure even if it "works")

- Any number in the README that the repo cannot reproduce, or results tuned on the golden set.
- A surprise AWS bill.
- A notebook-only project; notebooks may explore, but the pipeline is code with tests.
- A project that never ships: every stage must end in something working that adds one CV fact.
- Claiming a skill on the CV before its stage is done, or claiming "deployed on AWS GPU".
- Training on outputs of a model whose terms forbid it.

## Constraints

- **Public repo**, so only data with licences that allow it; the licence of each dataset is
  checked and recorded in a data card before use. Fictional help-centre content only.
- **Model-output terms:** Claude (Anthropic API or Bedrock) is used only as a judge and as the
  baseline, never to generate training data, because Anthropic's terms restrict using outputs
  to train other models. Training data (help articles, grounded replies, preference pairs) is
  generated by an open-weight teacher model with a permissive licence, run locally.
- **Hardware:** Robert's laptop has an NVIDIA RTX 5070 Ti (16 GB VRAM, Blackwell), 8 CPU
  cores, ~15 GB RAM in WSL2. All training, the teacher, the local judge and vLLM serving run
  locally. The CUDA build of PyTorch, vLLM and bitsandbytes must support Blackwell (sm_120,
  CUDA 12.8+; the CUDA 13.0 build is used); this is verified in stage 0 before anything else.
- **Python version:** 3.14, the newest the whole stack supports (vLLM 0.34 requires <3.15;
  PyTorch, TRL, PEFT and bitsandbytes already support it). PyTorch 2.14.0 from the CUDA 13.0
  index, matching vLLM's pin.
- **Budget: as cheap as possible.** AWS is used for S3 (datasets and artifacts), IAM (a
  least-privilege user) and Bedrock (the baseline on the golden set, and the agent fallback).
  One GPU instance only for the stage 7 benchmark (on-demand `g6.xlarge`, not Spot, so an
  interruption cannot spoil a measurement; every session ends with terminate and a check
  for leftover EBS volumes and IPs). AWS Budgets alarms at $2 / $5 / $10 are created before any
  paid call, with credits excluded so alerts show real usage, plus a $40 cap for the GPU part.
  The account is on the Paid plan (needed for GPU instances); Free Tier credits ($100, up to
  $200 with activities, expiring 12 months after account creation) cover the expected spend.
  Never join an AWS Organization (it voids the credits).
- **Robert's conventions:** uv, ruff, mypy (strict where practical; ML libraries are loosely
  typed), pytest, test-first; no code comments or docstrings; coaching mode (Robert writes the
  code, Claude writes failing tests, explains concepts, reviews).
- **Time:** flexible, aimed at 4–6 weeks part-time. If it slips, cut in this order: the
  fine-tuned pretrained encoder, the from-scratch transformer (keep the embedding-bag model),
  best-of-4 reranking. Never cut: NumPy + PyTorch training, LoRA SFT, DPO, vLLM serving, the
  LangGraph agent, the evals.

## Approaches considered

1. **One new repo, built in stages (chosen).** One end-to-end system and one story; each stage
   is shippable and becomes a CV fact when done.
2. Several small repos, one per skill: faster to show something, but disconnected; interviewers
   value one working system.
3. Inside the jobhunt repo: mixes a learning project with personal-data concerns and bloats it.

Project idea chosen: SupportPilot (over FitGrader, which needs hand-made labels and has thin RAG,
and over document-image projects, since Robert chose LLM work). Cloud: AWS, cheapest variant.
Build mode: coaching.

## Decided parts of the how

- Data:
  - BANKING77 (PolyAI) for intents; licence to be confirmed (believed CC-BY-4.0).
  - Help centre: Robert writes the outline (article titles per intent); the open-weight
    teacher drafts the articles; Robert reviews a sample; the data card records how they were
    made.
  - Grounded SFT replies and preference pairs: generated by the open-weight teacher from
    (ticket, retrieved articles); pairs ranked by the local judge, a subset checked by Robert.
  - Bitext retail-banking support data: optional extra material for tone, only if its licence
    (believed CDLA-Sharing-1.0) is confirmed compatible.
- Base model: an Apache-2.0 open-weight instruct model of ~1.5–3B parameters (e.g. a current
  Qwen release), chosen in stage 0 by what fits 16 GB for LoRA/DPO and serves on vLLM. The
  teacher/judge: the largest permissively licensed model that runs on 16 GB (quantized).
- Stage order (each ends with tests green, a results line in the README, and one CV fact):
  0. Repo, tooling, GPU/CUDA check, data download + data cards, AWS account guardrails
  1. NumPy intent model
  2. PyTorch intent model + profiler + calibration
  3. Help centre + RAG + retrieval eval
  4. Golden test set + evaluators + judge check + MLflow + CI regression gate
  5. Teacher-generated grounded replies + LoRA SFT reply model
  6. Preference pairs + reward model + DPO
  7. vLLM serving + load test, measured on local 5070 Ti and AWS L4, + Bedrock comparison
  8. LangGraph agent with human handoff, checkpointing, retries, Langfuse
  9. FastAPI + Docker + README results + model/data cards

## Calls made by Claude (for Robert to check)

- Open-weight teacher instead of Claude for all training data (terms of use, and so the Claude
  baseline isn't answering from text in its own style).
- Help centre covers all 77 intents by construction; Bitext demoted to optional.
- Golden ticket schema as listed in goal 6.
- Reward model: held-out pairwise accuracy, plus an optional best-of-4 reranker in the agent.
- Local judge for bulk scoring, validated against Robert's labels and a Claude spot-check.
- AWS GPU numbers are measured on a `g6.xlarge` (L4) in a planned session; cost uses the
  published on-demand price × measured hours, and the README says which instance and region.

## Left to the builder

- Exact libraries within the named families (e.g. FAISS vs Chroma vs pgvector for vectors,
  locust vs k6 for load tests), file layout, config format.
- Exact model checkpoints and hyperparameters, within the 16 GB VRAM limit.
- Golden-set sampling method, as long as it is stratified by intent and never trained on.
- Judge rubric wording, as long as it is written down and versioned.
- Which intents count as sensitive (always hand off), as long as the list is written down.

## Amendments

- 2026-12-02: Stage 7 measures AWS GPU serving on one `g6.xlarge` (L4) instead of estimating
  it, using the Free Tier credits. Training stays local. Account upgraded to the Paid plan.
- 2026-12-02: AWS region is eu-north-1 (Stockholm) for everything (bucket, GPU, CLI default),
  because `g6.xlarge` is offered there (eu-north-1a/b) and not in eu-central-1.
