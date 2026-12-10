# Devlog

## 2026-12-10

- Goal today: write the Milestone 2 plan; group tests by package; M2 Task 1 (teacher test run).
- Plan: `docs/superpowers/plans/2026-12-10-supportpilot-milestone-2.md`. Teacher
  `Qwen/Qwen3-VL-8B-Instruct-FP8`, embeddings `ibm-granite/granite-embedding-small-english-r2`,
  FAISS, no chunking, local MLflow, ~120 articles.
- Rejected teachers: Qwen4-35B-A3B and Qwen3.6-35B-A3B-NVFP4. Both are MoE models with 35B total
  parameters: about 23–57 GB of weights, although only 3B are active per token. Every expert
  must be in memory, so they don't fit 16 GB.
- Tests moved into package folders (#12). Stuck on: after the move, `collect_ignore` in
  `tests/conftest.py` no longer matched, so a run without vLLM failed to collect. → Fixed by
  moving the ignore to `tests/env/conftest.py` (#13). `collect_ignore` paths are relative to
  the conftest's own folder.
- Expected (Task 1): the teacher fits 16 GB with `gpu_memory_utilization` about 0.85 and
  `max_model_len` 4096.
- Result (Task 1): it fits. `tests/env/test_teacher_env.py` passes.
  `scripts/teacher_smoke.py`: load 30.8 s (engine init 14.6 s), 86.6 tokens/s on one request
  (about 690 tokens in 8.0 s).
- Memory (vLLM log): weights 8.89 GiB (vision encoder not loaded with `limit_mm_per_prompt` 0),
  activations 0.62 GiB, CUDA graphs 0.38 GiB, KV cache 2.81 GiB = 20,450 tokens. Budget 13.51 of
  15.89 GiB; Windows used about 1.3 GiB. Peak about 14.8 GiB. vLLM suggests
  `kv_cache_memory` (3.24 GiB) as a fixed alternative to `gpu_memory_utilization` if free memory
  varies.
- Stuck on: the defaults `max_model_len` (full context) and `gpu_memory_utilization` 0.9 don't
  fit. Two message bugs (`"context"` instead of `"content"`; one dict with system/user keys)
  that still produce output → check `finish_reason` and print the text.
- Article verdict (`card_arrival`): on topic, good structure, Markdown headings, about 520 words
  for a 250–500 request. Problems: a real-format phone number and email, invented
  timelines/fees (every article would invent different facts), an invented "Updated" date,
  emojis, a sign-off.
- For Task 5: a fixed bank fact sheet in the prompt, `[PHONE]`/`[EMAIL]` placeholders, no dates,
  emojis or sign-offs, skip outputs with `finish_reason == "length"`, all prompts in one batched
  call (about 24 requests of about 850 tokens fit in the KV cache).
- Next: commit Task 1; Task 2 (retrieval and tracking dependencies on Python 3.14).
