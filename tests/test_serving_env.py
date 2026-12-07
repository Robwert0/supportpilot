import pytest
import torch


@pytest.mark.gpu
def test_bitsandbytes_4bit_linear_runs() -> None:
    import bitsandbytes as bnb

    layer = bnb.nn.Linear4bit(64, 32, compute_dtype=torch.bfloat16).cuda()
    out = layer(torch.randn(4, 64, device="cuda", dtype=torch.bfloat16))
    assert out.shape == (4, 32)
    assert torch.isfinite(out).all()


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.network
def test_vllm_generates_text() -> None:
    from vllm import LLM, SamplingParams

    llm = LLM(model="Qwen/Qwen2.5-0.5B-Instruct", gpu_memory_utilization=0.5, max_model_len=512)
    out = llm.generate(["Say hello."], SamplingParams(max_tokens=8, temperature=0))
    assert out[0].outputs[0].text.strip()
