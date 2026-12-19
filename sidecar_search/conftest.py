__lazy_modules__ = ["torch", "torch.cuda"]

from contextlib import nullcontext

import pytest
import torch
import torch.cuda

type DeviceLikeType = str | torch.device | int

# stash the real versions to prevent recursion
_real_to = torch.Tensor.to
_real_empty_like = torch.empty_like


class _FakeEvent:
    # the devices below are fictional, so there is no copy to signal or await
    def record(self) -> None: ...

    def synchronize(self) -> None: ...


def _to(
    self: torch.Tensor,
    device: DeviceLikeType | torch.dtype | None = None,
    dtype: torch.dtype | None = None,
    non_blocking: bool = False,
    copy: bool = False,
    *,
    memory_format: torch.memory_format | None = None,
) -> torch.Tensor:
    if isinstance(device, torch.dtype):  # `.to(dtype)` binds the first slot
        device, dtype = None, device
    if (
        isinstance(device, DeviceLikeType.__value__)
        and torch.device(device).type == "cuda"
    ):
        return self
    return _real_to(
        self,
        device,
        dtype,
        non_blocking=non_blocking,
        copy=copy,
        memory_format=memory_format,
    )


def _empty_like(
    input: torch.Tensor,
    *,
    memory_format: torch.memory_format | None = None,
    dtype: torch.dtype | None = None,
    layout: torch.layout | None = None,
    device: DeviceLikeType | None = None,
    pin_memory: bool | None = False,
    requires_grad: bool | None = False,
) -> torch.Tensor:
    if (
        isinstance(device, DeviceLikeType.__value__)
        and torch.device(device).type == "cuda"
    ):
        device = "cpu"
    return _real_empty_like(
        input,
        memory_format=memory_format,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=False,  # pinned CPU memory requires CUDA
        requires_grad=requires_grad,
    )


@pytest.fixture()
def mock_gpu_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # the suite runs against a 4-GPU machine the driver does not have, so every
    # call that would reach the driver is answered here instead of at the site
    # TODO: record what is answered, so the suite can check the encoder made
    #       the calls; a transfer deleted outright passes today
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.Tensor, "to", _to)
    monkeypatch.setattr(torch, "empty_like", _empty_like)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
