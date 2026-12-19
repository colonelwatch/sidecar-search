__lazy_modules__ = ["torch", "torch.cuda"]

from contextlib import nullcontext

import pytest
import torch
import torch.cuda

_real_to = torch.Tensor.to


class _FakeEvent:
    # the devices below are fictional, so there is no copy to signal or await
    def record(self) -> None: ...

    def synchronize(self) -> None: ...


def _to(
    self: torch.Tensor,
    device: torch.device | torch.dtype | int | str | None = None,
    dtype: torch.dtype | None = None,
    non_blocking: bool = False,
    copy: bool = False,
    *,
    memory_format: torch.memory_format | None = None,
) -> torch.Tensor:
    if isinstance(device, torch.dtype):  # `.to(dtype)` binds the first slot
        device, dtype = None, device
    if isinstance(device, str | torch.device) and torch.device(device).type == "cuda":
        return self  # the driver has none of these, so the move goes nowhere
    return _real_to(
        self,
        device,
        dtype,
        non_blocking=non_blocking,
        copy=copy,
        memory_format=memory_format,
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
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
