from pathlib import Path
from unittest.mock import ANY, MagicMock, call, create_autospec

import pytest
from pydantic_settings import CliApp

from .. import args as index_args
from .. import cli as index_cli
from ..args import index_scope
from ..clean.cli import IndexClean
from ..cli import Index
from ..fill.cli import IndexFill
from ..train.cli import IndexTrain
from ..tune.cli import IndexTune


@pytest.fixture
def mock_index_train_cli_cmd(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    mock: MagicMock = create_autospec(spec=IndexTrain.cli_cmd)
    monkeypatch.setattr(IndexTrain, "cli_cmd", mock)
    return mock


@pytest.fixture
def mock_index_clean_cli_cmd(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    mock: MagicMock = create_autospec(spec=IndexClean.cli_cmd)
    monkeypatch.setattr(IndexClean, "cli_cmd", mock)
    return mock


class TestIndex:
    def test_shared_args_forwarded(
        self,
        mock_index_train_cli_cmd: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        src = tmp_path / "src"
        src.mkdir()
        out = tmp_path / "out"
        scope = MagicMock()
        monkeypatch.setattr(index_cli, "index_scope", scope)
        parent = MagicMock()
        parent.attach_mock(scope, "scope")
        parent.attach_mock(scope.return_value, "ctx")
        parent.attach_mock(mock_index_train_cli_cmd, "train")

        _ = CliApp.run(
            Index, cli_args=["-B", str(out), "--use-cache", "train", str(src)]
        )

        parent.assert_has_calls(
            [
                call.scope(out, True),
                call.ctx.__enter__(),
                call.train(ANY),
                call.ctx.__exit__(None, None, None),
            ]
        )

    def test_clean_skips_side_effects(
        self,
        mock_index_clean_cli_cmd: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        out = tmp_path / "out"
        scope = MagicMock()
        prepare = MagicMock()
        monkeypatch.setattr(index_cli, "index_scope", scope)
        monkeypatch.setattr(index_args, "prepare_side_effects", prepare)

        _ = CliApp.run(Index, cli_args=["-B", str(out), "clean"])

        scope.assert_not_called()
        prepare.assert_not_called()
        mock_index_clean_cli_cmd.assert_called_once()

    def test_raise_on_progress_flag(self, tmp_path: Path) -> None:
        src = tmp_path / "src"
        src.mkdir()

        with pytest.raises(SystemExit, match="2"):
            _ = CliApp.run(Index, cli_args=["-P", "train", str(src)])


def test_tune_raise_on_missing_empty_index(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    out = tmp_path / "out"
    out.mkdir()

    with index_scope(out, False), pytest.raises(ValueError, match="empty index"):
        _ = IndexTune(source=src).check_inputs()


def test_fill_raise_on_missing_empty_index(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    out = tmp_path / "out"
    out.mkdir()

    with index_scope(out, False), pytest.raises(ValueError, match="empty index"):
        _ = IndexFill(source=src).check_inputs()
