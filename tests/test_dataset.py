import hashlib
from email.message import Message
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from sleepstager import dataset
from sleepstager.dataset import RemoteFile, download_file, local_nights, parse_checksums

SHA = "a" * 64
CONTENT = b"recording"


def line(name: str, folder: str = "sleep-cassette") -> str:
    return f"{SHA} {folder}/{name}"


def serve(root: Path, sha256: str) -> tuple[RemoteFile, str]:
    (root / "remote").mkdir()
    (root / "remote" / "a.edf").write_bytes(CONTENT)
    return RemoteFile("remote/a.edf", sha256), root.as_uri()


def test_signals_are_paired_with_annotations() -> None:
    text = "\n".join(
        [
            line("SC4012E0-PSG.edf"),
            line("SC4001EC-Hypnogram.edf"),
            line("SC4001E0-PSG.edf"),
            line("SC4012EC-Hypnogram.edf"),
            line("ST7011J0-PSG.edf", "sleep-telemetry"),
            line("RECORDS", "."),
        ]
    )
    recordings = parse_checksums(text)
    assert [(r.subject, r.night) for r in recordings] == [(0, 1), (1, 2)]
    assert recordings[0].psg.name == "SC4001E0-PSG.edf"
    assert recordings[0].hypnogram.name == "SC4001EC-Hypnogram.edf"


def test_missing_annotations_are_an_error() -> None:
    with pytest.raises(ValueError, match="subject 0, night 1"):
        parse_checksums(line("SC4001E0-PSG.edf"))


def test_download_saves_a_verified_file(tmp_path: Path) -> None:
    file, url = serve(tmp_path, hashlib.sha256(CONTENT).hexdigest())
    path = download_file(file, tmp_path / "out", url)
    assert path.read_bytes() == CONTENT


def test_correct_file_is_not_downloaded_again(tmp_path: Path) -> None:
    (tmp_path / "a.edf").write_bytes(CONTENT)
    file = RemoteFile("missing/a.edf", hashlib.sha256(CONTENT).hexdigest())
    assert download_file(file, tmp_path, tmp_path.as_uri()) == tmp_path / "a.edf"


def test_corrupted_download_leaves_nothing_behind(tmp_path: Path) -> None:
    file, url = serve(tmp_path, SHA)
    with pytest.raises(ValueError, match="Checksum mismatch"):
        download_file(file, tmp_path / "out", url)
    assert list((tmp_path / "out").iterdir()) == []


def fail_first(monkeypatch: pytest.MonkeyPatch, failures: int, status: int) -> list[str]:
    """Make the first requests end with an error. Return the list of requested addresses."""
    requests: list[str] = []

    def flaky(url: str, timeout: float) -> Any:
        requests.append(url)
        if len(requests) <= failures:
            raise HTTPError(url, status, "error", Message(), None)
        return urlopen(url, timeout=timeout)

    monkeypatch.setattr(dataset, "urlopen", flaky)
    monkeypatch.setattr(dataset, "RETRY_SECONDS", 0)
    return requests


def test_server_errors_are_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    requests = fail_first(monkeypatch, 2, 502)
    file, url = serve(tmp_path, hashlib.sha256(CONTENT).hexdigest())
    assert download_file(file, tmp_path / "out", url).read_bytes() == CONTENT
    assert len(requests) == 3


def test_missing_file_is_not_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    requests = fail_first(monkeypatch, 1, 404)
    file, url = serve(tmp_path, SHA)
    with pytest.raises(HTTPError):
        download_file(file, tmp_path / "out", url)
    assert len(requests) == 1


def test_only_complete_nights_are_listed(tmp_path: Path) -> None:
    for name in ("SC4122E0-PSG.edf", "SC4122EV-Hypnogram.edf", "SC4131E0-PSG.edf"):
        (tmp_path / name).touch()
    (tmp_path / "SC4141E0-PSG.edf.part").touch()
    nights = local_nights(tmp_path)
    assert [(n.subject, n.night) for n in nights] == [(12, 2)]
    assert nights[0].hypnogram.name == "SC4122EV-Hypnogram.edf"
