from ..args import get_progress, progress_scope


def test_progress_scope_resets() -> None:
    with progress_scope(True):
        inside = get_progress()

    assert inside is True
    assert get_progress() is False
