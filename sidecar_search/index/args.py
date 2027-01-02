__lazy_modules__ = ["datasets"]

from abc import ABC, abstractmethod
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from datasets import disable_progress_bars

from sidecar_search.args import get_progress
from sidecar_search.utils.cache_utils import seal_hf_cache, seal_persistent_cache

# NOTE: ContextVars do not propagate to worker threads; read only on the
#       thread that entered the scope (as gpu_utils does with its exit stack).
_build_dir: ContextVar[Path] = ContextVar("build_dir", default=Path("."))
_use_cache: ContextVar[bool] = ContextVar("use_cache", default=False)


@contextmanager
def index_scope(build: Path, cache: bool) -> Generator[None, None, None]:
    build_token = _build_dir.set(build)
    cache_token = _use_cache.set(cache)
    try:
        yield
    finally:
        _build_dir.reset(build_token)
        _use_cache.reset(cache_token)


def get_build_dir() -> Path:
    return _build_dir.get()


def get_use_cache() -> bool:
    return _use_cache.get()


def empty_index_path() -> Path:
    return get_build_dir() / "empty.faiss"


def untuned_params_path() -> Path:
    return get_build_dir() / "untuned.json"


def params_path() -> Path:
    return get_build_dir() / "params.json"


def ids_path() -> Path:
    return get_build_dir() / "ids.parquet"


def index_paths() -> tuple[Path, Path]:
    return get_build_dir() / "index.faiss", get_build_dir() / "ondisk.ivfdata"


def prepare_side_effects() -> None:
    if not get_use_cache():
        seal_hf_cache()
        seal_persistent_cache()
    if not get_progress():
        disable_progress_bars()
    get_build_dir().mkdir(exist_ok=True)


class IndexMixin(ABC):
    def check_inputs(self) -> None:
        # NOTE: commands that create their inputs have nothing to check
        pass

    @abstractmethod
    def cli_cmd(self) -> None:
        self.check_inputs()
        prepare_side_effects()
