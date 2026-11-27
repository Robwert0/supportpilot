from typing import TypedDict

import torch


class GpuInfo(TypedDict):
    torch_version: str
    cuda: str | None
    device_name: str
    capability: tuple[int, int]
    VRAM: str


def check_gpu() -> GpuInfo:
    torch_version = torch.__version__
    cuda = torch.version.cuda
    device_name = torch.cuda.get_device_name()
    capability = torch.cuda.get_device_capability()
    free, total = torch.cuda.mem_get_info()
    free_gib, total_gib = free / 1024**3, total / 1024**3

    return GpuInfo(
        torch_version=torch_version,
        cuda=cuda,
        device_name=device_name,
        capability=capability,
        VRAM=f"Free {free_gib:.2f} GiB, Total {total_gib:.2f} GiB",
    )


if __name__ == "__main__":
    print(check_gpu())
