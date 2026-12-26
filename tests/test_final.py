from pathlib import Path

import pytest

from sleepstager.final import check_unused


def test_test_set_is_used_only_once(tmp_path: Path) -> None:
    path = tmp_path / "test.json"
    check_unused(path)
    path.write_text("{}")
    with pytest.raises(SystemExit, match="already"):
        check_unused(path)
