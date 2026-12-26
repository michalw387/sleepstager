"""Download the Sleep Cassette part of the Sleep-EDF Expanded dataset from PhysioNet."""

import argparse
import hashlib
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from sleepstager.splits import SAMPLES

BASE_URL = "https://physionet.org/files/sleep-edfx/1.0.0"
DEFAULT_DIR = Path("data/sleep-edf")
TIMEOUT_SECONDS = 60
PARALLEL_DOWNLOADS = 3
ATTEMPTS = 6
RETRY_SECONDS = 5  # longer after every failure

# SC4ssNxx: ss is the subject, N the night. The last two characters differ between
# the signal file and its annotations, so files are paired by subject and night.
_FILE_LINE = re.compile(
    r"^(?P<sha256>[0-9a-f]{64})\s+"
    r"(?P<path>sleep-cassette/SC4(?P<subject>\d{2})(?P<night>\d)\w{2}-(?P<kind>PSG|Hypnogram)\.edf)$"
)


@dataclass(frozen=True)
class RemoteFile:
    path: str
    sha256: str

    @property
    def name(self) -> str:
        return self.path.rsplit("/", 1)[-1]


@dataclass(frozen=True)
class Recording:
    """One night of one subject: the signals and the expert annotations."""

    subject: int
    night: int
    psg: RemoteFile
    hypnogram: RemoteFile


def parse_checksums(text: str) -> list[Recording]:
    """Build the list of recordings from the dataset's SHA256SUMS.txt."""
    files: dict[tuple[int, int], dict[str, RemoteFile]] = {}
    for line in text.splitlines():
        if match := _FILE_LINE.match(line.strip()):
            key = int(match["subject"]), int(match["night"])
            files.setdefault(key, {})[match["kind"]] = RemoteFile(match["path"], match["sha256"])
    recordings = []
    for (subject, night), pair in sorted(files.items()):
        if pair.keys() != {"PSG", "Hypnogram"}:
            raise ValueError(f"Incomplete recording: subject {subject}, night {night}")
        recordings.append(Recording(subject, night, pair["PSG"], pair["Hypnogram"]))
    return recordings


def sha256_of(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def save_url(url: str, path: Path) -> None:
    """Save a file, trying again when the server is overloaded or the connection breaks."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urlopen(url, timeout=TIMEOUT_SECONDS) as response, path.open("wb") as out:
                shutil.copyfileobj(response, out)
            return
        except (URLError, ConnectionError, TimeoutError) as error:
            permanent = isinstance(error, HTTPError) and error.code < 500
            if permanent or attempt == ATTEMPTS:
                raise
            time.sleep(RETRY_SECONDS * attempt)


def download_file(file: RemoteFile, directory: Path, base_url: str = BASE_URL) -> Path:
    """Download a file unless a correct copy exists. A broken download never gets the final name."""
    target = directory / file.name
    if target.exists() and sha256_of(target) == file.sha256:
        return target
    directory.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    save_url(f"{base_url}/{file.path}", partial)
    if sha256_of(partial) != file.sha256:
        partial.unlink()
        raise ValueError(f"Checksum mismatch: {file.name}")
    return partial.replace(target)


def fetch_recordings() -> list[Recording]:
    with urlopen(f"{BASE_URL}/SHA256SUMS.txt", timeout=TIMEOUT_SECONDS) as response:
        return parse_checksums(response.read().decode())


@dataclass(frozen=True)
class Night:
    """A downloaded recording."""

    subject: int
    night: int
    psg: Path
    hypnogram: Path


def local_nights(directory: Path = DEFAULT_DIR) -> list[Night]:
    """List the downloaded recordings that have both the signals and the annotations."""
    nights = []
    for psg in sorted(directory.glob("SC4*-PSG.edf")):
        prefix = psg.name[:6]  # SC4ssN
        for hypnogram in directory.glob(f"{prefix}*-Hypnogram.edf"):
            nights.append(Night(int(prefix[3:5]), int(prefix[5]), psg, hypnogram))
    return nights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", type=int, help="number of subjects, all by default")
    parser.add_argument(
        "--samples", action="store_true", help="download only the samples shown in the application"
    )
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()

    recordings = fetch_recordings()
    if args.samples:
        recordings = [r for r in recordings if r.psg.name[:6] in SAMPLES]
    else:
        chosen = sorted({r.subject for r in recordings})[: args.subjects]
        recordings = [r for r in recordings if r.subject in chosen]
    files = [f for r in recordings for f in (r.psg, r.hypnogram)]
    with ThreadPoolExecutor(PARALLEL_DOWNLOADS) as pool:
        for done, path in enumerate(pool.map(lambda f: download_file(f, args.dir), files), 1):
            print(f"[{done}/{len(files)}] {path.name}", flush=True)


if __name__ == "__main__":
    main()
