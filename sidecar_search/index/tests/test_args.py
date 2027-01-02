from pathlib import Path
from unittest.mock import MagicMock, call

import pytest

from sidecar_search.args import progress_scope

from .. import args as index_args
from ..args import (
    IndexMixin,
    empty_index_path,
    get_build_dir,
    get_use_cache,
    ids_path,
    index_paths,
    index_scope,
    params_path,
    prepare_side_effects,
    untuned_params_path,
)


def test_index_scope_resets() -> None:
    with index_scope(Path("out"), True):
        inside_build_dir = get_build_dir()
        inside_cache = get_use_cache()

    assert inside_build_dir == Path("out")
    assert inside_cache is True
    assert get_build_dir() == Path(".")
    assert get_use_cache() is False


def test_empty_index_path() -> None:
    with index_scope(Path("out"), False):
        empty = empty_index_path()

    assert empty == Path("out") / "empty.faiss"


def test_untuned_params_path() -> None:
    with index_scope(Path("out"), False):
        untuned = untuned_params_path()

    assert untuned == Path("out") / "untuned.json"


def test_params_path() -> None:
    with index_scope(Path("out"), False):
        params = params_path()

    assert params == Path("out") / "params.json"


def test_ids_path() -> None:
    with index_scope(Path("out"), False):
        ids = ids_path()

    assert ids == Path("out") / "ids.parquet"


def test_index_paths() -> None:
    with index_scope(Path("out"), False):
        paths = index_paths()

    assert paths == (Path("out") / "index.faiss", Path("out") / "ondisk.ivfdata")


def test_prepare_side_effects(
    mock_seal_hf_cache: MagicMock,
    mock_seal_persistent_cache: MagicMock,
    mock_disable_progress_bars: MagicMock,
    tmp_path: Path,
) -> None:
    out = tmp_path / "out"

    with index_scope(out, False), progress_scope(False):
        prepare_side_effects()

    mock_seal_hf_cache.assert_called_once()
    mock_seal_persistent_cache.assert_called_once()
    mock_disable_progress_bars.assert_called_once()
    assert out.exists()


@pytest.mark.usefixtures("mock_disable_progress_bars")
def test_no_seal_with_cache(
    mock_seal_hf_cache: MagicMock,
    mock_seal_persistent_cache: MagicMock,
    tmp_path: Path,
) -> None:
    out = tmp_path / "out"

    with index_scope(out, True):
        prepare_side_effects()

    mock_seal_hf_cache.assert_not_called()
    mock_seal_persistent_cache.assert_not_called()


@pytest.mark.usefixtures("mock_seal_hf_cache")
def test_no_disable_with_progress(
    mock_disable_progress_bars: MagicMock,
) -> None:
    with progress_scope(True):
        prepare_side_effects()

    mock_disable_progress_bars.assert_not_called()


class _TestCommand(IndexMixin):
    def cli_cmd(self) -> None:
        super().cli_cmd()


class TestIndexMixin:
    def test_check_inputs_before_prepare(self, monkeypatch: pytest.MonkeyPatch) -> None:
        check = MagicMock()
        prepare = MagicMock()
        parent = MagicMock()
        parent.attach_mock(check, "check")
        parent.attach_mock(prepare, "prepare")

        class _CheckedCommand(_TestCommand):
            def check_inputs(self) -> None:
                check()

        monkeypatch.setattr(index_args, "prepare_side_effects", prepare)

        _ = _CheckedCommand().cli_cmd()

        parent.assert_has_calls([call.check(), call.prepare()])

    def test_raise_on_missing_cli_cmd(self) -> None:
        class _Broken(IndexMixin): ...

        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            _ = _Broken()  # pyrefly: ignore[bad-instantiation]  # the raise is the test
