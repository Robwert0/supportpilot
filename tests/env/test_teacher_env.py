import pytest
from vllm import LLM, SamplingParams


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.network
def test_teacher_chat() -> None:
    llm = LLM(
        model="Qwen/Qwen3-VL-8B-Instruct-FP8",
        gpu_memory_utilization=0.85,
        max_model_len=512,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    out = llm.chat(
        [
            {
                "role": "user",
                "content": "Say Hello.",
            }
        ],
        SamplingParams(max_tokens=32, temperature=0),
    )
    assert out[0].outputs[0].text.strip()
