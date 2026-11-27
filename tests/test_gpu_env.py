import pytest
import torch

pytestmark = pytest.mark.gpu


def test_cuda_sees_the_blackwell_gpu() -> None:
    assert torch.cuda.is_available()
    assert torch.cuda.get_device_capability(0) >= (12, 0)


def test_torch_was_built_for_sm_120() -> None:
    assert "sm_120" in torch.cuda.get_arch_list()


def test_bf16_matmul_runs_on_gpu() -> None:
    a = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    assert torch.isfinite(a @ a).all()
