from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

# NOTE: ContextVars do not propagate to worker threads; read only on the
#       thread that entered the scope (as gpu_utils does with its exit stack).
_progress: ContextVar[bool] = ContextVar("progress", default=False)


@contextmanager
def progress_scope(value: bool) -> Generator[None, None, None]:
    token = _progress.set(value)
    try:
        yield
    finally:
        _progress.reset(token)


def get_progress() -> bool:
    return _progress.get()
