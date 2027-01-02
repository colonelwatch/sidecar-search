from unittest.mock import MagicMock

import pytest

from .. import args as index_args


@pytest.fixture
def mock_seal_hf_cache(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    mock = MagicMock()
    monkeypatch.setattr(index_args, "seal_hf_cache", mock)
    return mock


@pytest.fixture
def mock_seal_persistent_cache(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    mock = MagicMock()
    monkeypatch.setattr(index_args, "seal_persistent_cache", mock)
    return mock


@pytest.fixture
def mock_disable_progress_bars(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    mock = MagicMock()
    monkeypatch.setattr(index_args, "disable_progress_bars", mock)
    return mock
