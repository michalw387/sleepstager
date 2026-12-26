"""Save a trained network as ONNX, the format the application runs without PyTorch."""

import argparse
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from sleepstager.analysis import stage_probabilities
from sleepstager.dataset import DEFAULT_DIR
from sleepstager.epochs import EPOCH_SAMPLES
from sleepstager.network import SleepNet
from sleepstager.settings import Settings
from sleepstager.splits import Split
from sleepstager.training import CONFIGS, build, load_split, predict


class Stager(nn.Module):
    """What the application needs: one recording in, the probability of every stage out."""

    def __init__(self, network: SleepNet) -> None:
        super().__init__()
        self.network = network

    def forward(self, signal: Tensor) -> Tensor:
        scores: Tensor = self.network(signal.unsqueeze(0))[0]
        return scores.softmax(dim=1)


def export(network: SleepNet, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    example = torch.zeros(3, EPOCH_SAMPLES)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # notes about the exporter itself, nothing to act on
        torch.onnx.export(
            Stager(network).eval(),
            (example,),
            path,
            input_names=["signal"],
            output_names=["probabilities"],
            dynamic_shapes=({0: torch.export.Dim("epochs", min=1)},),
            external_data=False,
            verbose=False,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=CONFIGS)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=Settings().model_path)
    args = parser.parse_args()

    network = build(CONFIGS[args.name])
    network.load_state_dict(torch.load(args.models / f"{args.name}.pt", map_location="cpu"))
    network.eval()
    export(network, args.out)

    different = total = 0
    for night in load_split(args.dir, Split.VALIDATION):
        stages = stage_probabilities(night.epochs, args.out).argmax(axis=1)
        different += int(np.sum(stages != predict(network, night, "cpu").predicted))
        total += len(stages)
    print(f"{args.out}: {different} of {total} validation epochs differ from PyTorch")
    if different:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
