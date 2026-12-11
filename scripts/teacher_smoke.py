import time

from vllm import LLM, SamplingParams

from supportpilot import config


def main() -> None:
    load_start = time.perf_counter()
    llm = LLM(
        model=config.TEACHER_MODEL,
        gpu_memory_utilization=config.TEACHER.gpu_memory_utilization,
        max_model_len=config.TEACHER.max_model_len,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    load_seconds = time.perf_counter() - load_start
    chat_start = time.perf_counter()
    out = llm.chat(
        [
            {
                "role": "system",
                "content": "You wreite help-center articles for a fictional bank",
            },
            {
                "role": "user",
                "content": "Write the article 'When will my new card arrive ?' for intent card_arrival, 250-500 words, Markdown.",
            },
        ],
        SamplingParams(max_tokens=800),
    )
    gen_seconds = time.perf_counter() - chat_start
    tokens = len(out[0].outputs[0].token_ids) / gen_seconds
    print(
        f"Tokens/s: {tokens:.3f}, Load seconds: {load_seconds:.3f}, Chat seconds: {gen_seconds:.3f}\n {out[0].outputs[0].text}"
    )


if __name__ == "__main__":
    main()
