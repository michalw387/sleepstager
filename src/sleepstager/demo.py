"""Save the results of the sample recordings as files for the static demo page."""

import argparse
from pathlib import Path

from pydantic import TypeAdapter

from sleepstager.analysis import analyse
from sleepstager.api import SampleResponse, list_samples, to_csv
from sleepstager.settings import Settings
from sleepstager.storage import sample_nights

DEFAULT_OUT = Path("frontend/public/demo")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    settings = Settings()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, night in sample_nights(settings.samples_dir).items():
        analysis = analyse(night.psg, settings.model_path, night.hypnogram)
        (args.out / f"{name}.json").write_text(analysis.model_dump_json())
        (args.out / f"{name}.csv").write_text(to_csv(analysis))
        print(name)
    samples = TypeAdapter(list[SampleResponse]).dump_json(list_samples(settings.samples_dir))
    (args.out / "samples.json").write_bytes(samples)


if __name__ == "__main__":
    main()
