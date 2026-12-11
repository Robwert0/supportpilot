import pytest
from vllm import LLM, SamplingParams

from supportpilot import config


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.network
def test_teacher_chat() -> None:
    llm = LLM(
        model=config.TEACHER_MODEL,
        gpu_memory_utilization=config.TEACHER.gpu_memory_utilization,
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
