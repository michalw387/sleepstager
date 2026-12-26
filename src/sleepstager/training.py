"""Train the neural networks and score them on the validation subjects."""

import argparse
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from sleepstager.dataset import DEFAULT_DIR, Night, local_nights
from sleepstager.epochs import UNSCORED, Labels, Signal, load_epochs, load_labels, sleep_window
from sleepstager.evaluation import (
    DEFAULT_RESULTS,
    NightPrediction,
    evaluate,
    format_report,
    save_report,
)
from sleepstager.network import SleepNet
from sleepstager.splits import Split, split_of
from sleepstager.stages import Stage


@dataclass(frozen=True)
class Config:
    channels: int = 32
    context: int = 0  # size of the recurrent layer, 0 for none
    sequence: int = 1  # epochs in one training example
    batch: int = 256  # examples in one step
    margin: int | None = 60  # epochs of wake kept around sleep, None for the full recording
    balance: float = 0.5  # weight of rare stages: 0 same as others, 1 inverse to their frequency
    gain: float = 0.0  # random change of the amplitude, 0.2 means up to 20%
    dropout: float = 0.3
    rounds: int = 15  # passes through the training set
    learning_rate: float = 1e-3


# Five of each kind, written down before the first result, so there is a point to stop tuning.
_VARIANTS: list[dict[str, Any]] = [
    {},
    {"margin": None},
    {"margin": None, "balance": 1.0},
    {"margin": None, "gain": 0.2},
    {"margin": None, "gain": 0.2, "channels": 48, "rounds": 30},
]
_SINGLE = Config()  # stages every epoch on its own
_CONTEXT = Config(context=128, sequence=100, batch=16)  # sees 50 minutes at a time
CONFIGS = {
    f"{kind}-{number}": replace(base, **changes)
    for kind, base in {"cnn": _SINGLE, "context": _CONTEXT}.items()
    for number, changes in enumerate(_VARIANTS, 1)
}


@dataclass(frozen=True)
class NightSignal:
    subject: int
    epochs: Signal
    labels: Labels


def load_night(night: Night) -> NightSignal:
    epochs = load_epochs(night.psg)
    return NightSignal(night.subject, epochs, load_labels(night.hypnogram, len(epochs)))


def load_split(directory: Path, split: Split) -> list[NightSignal]:
    nights = [night for night in local_nights(directory) if split_of(night.subject) is split]
    with ProcessPoolExecutor(max_workers=4) as pool:
        return list(pool.map(load_night, nights))


def trim(night: NightSignal, margin: int | None) -> NightSignal:
    if margin is None:
        return night
    window = sleep_window(night.labels, margin)
    return NightSignal(night.subject, night.epochs[window], night.labels[window])


def draw_sequences(lengths: Sequence[int], sequence: int, random: np.random.Generator) -> list[int]:
    """Cut nights lying one after another into sequences and return their starts, shuffled.

    A random shift makes the cuts fall in different places every time. No sequence joins two nights.
    """
    starts: list[int] = []
    night_start = 0
    for length in lengths:
        shift = int(random.integers(min(sequence, max(1, length - sequence + 1))))
        starts += range(night_start + shift, night_start + length - sequence + 1, sequence)
        night_start += length
    random.shuffle(starts)
    return starts


def stage_weights(labels: Labels, balance: float) -> Tensor:
    counts = np.bincount(labels[labels != UNSCORED], minlength=len(Stage)).clip(1)
    weights = (counts.mean() / counts) ** balance
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


def build(config: Config) -> SleepNet:
    return SleepNet(config.channels, config.context, config.dropout)


def train(nights: Sequence[NightSignal], config: Config, device: str, seed: int = 0) -> SleepNet:
    """Train for a fixed number of rounds and return the last weights.

    Picking the best round on the validation set would make the networks look better than
    the baseline, which has no such choice.
    """
    torch.manual_seed(seed)
    random = np.random.default_rng(seed)
    trimmed = [trim(night, config.margin) for night in nights]
    # Half precision lets the whole training set stay in the memory of the graphics card.
    signal = torch.cat([torch.from_numpy(n.epochs).half().to(device) for n in trimmed])
    all_labels = np.concatenate([n.labels for n in trimmed])
    labels = torch.from_numpy(all_labels).long().to(device)
    lengths = [len(n.labels) for n in trimmed]

    model = build(config).to(device)
    loss_function = nn.CrossEntropyLoss(
        stage_weights(all_labels, config.balance).to(device), ignore_index=UNSCORED
    )
    optimizer = torch.optim.AdamW(model.parameters(), config.learning_rate, weight_decay=1e-2)
    rounds = [draw_sequences(lengths, config.sequence, random) for _ in range(config.rounds)]
    steps = sum(-(-len(starts) // config.batch) for starts in rounds)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, config.learning_rate, steps)
    offsets = torch.arange(config.sequence, device=device)

    model.train()
    for number, starts in enumerate(rounds, 1):
        began, total = time.monotonic(), torch.zeros((), device=device)
        order = torch.tensor(starts, device=device)
        for first in range(0, len(starts), config.batch):
            batch = order[first : first + config.batch]
            chosen = batch[:, None] + offsets
            examples = signal[chosen].float()
            if config.gain:
                change = torch.rand(len(batch), 1, 1, device=device) * 2 - 1
                examples = examples * (1 + config.gain * change)
            with torch.autocast(device, torch.bfloat16):
                scores = model(examples)
            loss = loss_function(scores.float().flatten(0, 1), labels[chosen].flatten())
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.detach() * len(batch)
        mean_loss, seconds = float(total) / len(starts), time.monotonic() - began
        print(f"round {number}: loss {mean_loss:.3f}, {seconds:.0f} s", flush=True)
    return model.eval()


@torch.inference_mode()
def predict(model: SleepNet, night: NightSignal, device: str) -> NightPrediction:
    """Stage a full recording in one go, the way the application does."""
    scores = model(torch.from_numpy(night.epochs).to(device).unsqueeze(0))[0]
    predicted = scores.argmax(dim=1).cpu().numpy().astype(np.int8)
    return NightPrediction(night.subject, night.labels, predicted)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=CONFIGS)
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--save-dir", type=Path, default=Path("models"))
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Test subjects are not even loaded here.
    nights = load_split(args.dir, Split.TRAIN)
    validation = load_split(args.dir, Split.VALIDATION)
    if not nights or not validation:
        parser.error(f"not enough recordings in {args.dir}, download them first")
    print(f"train: {len(nights)} nights, validation: {len(validation)} nights, on {device}")

    args.save_dir.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        config = CONFIGS[name]
        print(f"\n{name}: {config}")
        model = train(nights, config, device)
        report = evaluate([predict(model, night, device) for night in validation])
        print(format_report(name, report), flush=True)
        save_report(args.results, name, report, asdict(config))
        torch.save(model.state_dict(), args.save_dir / f"{name}.pt")


if __name__ == "__main__":
    main()
