from pathlib import Path
from unittest.mock import ANY, MagicMock, call, create_autospec

import pytest
from pydantic_settings import CliApp

from .. import cli as sidecar_cli
from ..cli import SidecarSearch
from ..init.cli import Init


@pytest.fixture
def mock_init_cli_cmd(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    mock: MagicMock = create_autospec(spec=Init.cli_cmd)
    monkeypatch.setattr(Init, "cli_cmd", mock)
    return mock


class TestSidecarSearch:
    def test_progress_before_subcommand(self, tmp_path: Path) -> None:
        model = CliApp.run(
            SidecarSearch, cli_args=["-P", "init", str(tmp_path / "new.db")]
        )

        assert model.progress

    def test_progress_default(self, tmp_path: Path) -> None:
        model = CliApp.run(SidecarSearch, cli_args=["init", str(tmp_path / "new.db")])

        assert not model.progress

    def test_progress_forwarded(
        self,
        mock_init_cli_cmd: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        scope = MagicMock()
        monkeypatch.setattr(sidecar_cli, "progress_scope", scope)
        parent = MagicMock()
        parent.attach_mock(scope, "scope")
        parent.attach_mock(scope.return_value, "ctx")
        parent.attach_mock(mock_init_cli_cmd, "init")

        _ = CliApp.run(SidecarSearch, cli_args=["-P", "init", str(tmp_path / "new.db")])

        parent.assert_has_calls(
            [
                call.scope(True),
                call.ctx.__enter__(),
                call.init(ANY),
                call.ctx.__exit__(None, None, None),
            ]
        )
