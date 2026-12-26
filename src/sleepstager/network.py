"""Neural networks that stage sleep from the raw EEG signal."""

import torch
from torch import Tensor, nn

from sleepstager.stages import Stage

SCALE_MICROVOLTS = 50.0
MAX_SCALED = 10.0  # larger values are artefacts, such as the electrode coming off


def convolution(inputs: int, outputs: int, size: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(inputs, outputs, size, stride, padding=size // 2, bias=False),
        nn.BatchNorm1d(outputs),
        nn.ReLU(),
    )


class EpochEncoder(nn.Module):
    """Describe one 30-second epoch with a vector, whatever its neighbours are."""

    def __init__(self, channels: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            # Half a second long, enough to recognise a slow wave or a piece of a spindle.
            convolution(1, channels, 50, stride=5),
            nn.MaxPool1d(4),
            nn.Dropout(dropout),
            convolution(channels, 2 * channels, 8),
            convolution(2 * channels, 2 * channels, 8),
            nn.MaxPool1d(4),
            convolution(2 * channels, 4 * channels, 8),
            convolution(4 * channels, 4 * channels, 8),
        )
        self.features = 8 * channels

    def forward(self, epochs: Tensor) -> Tensor:
        waves = self.layers(epochs.unsqueeze(1))
        # The mean says how common a pattern is in the epoch, the maximum if it is there at all.
        return torch.cat([waves.mean(dim=2), waves.amax(dim=2)], dim=1)


class SleepNet(nn.Module):
    """Give every epoch of a sequence a score for each stage.

    Input: microvolts, shaped (batch, epochs, samples). Output: (batch, epochs, stages).
    With `context` above 0 a recurrent layer of that size reads the sequence in both directions,
    so a stage also depends on the epochs around it.
    """

    def __init__(self, channels: int = 32, context: int = 0, dropout: float = 0.3) -> None:
        super().__init__()
        self.encoder = EpochEncoder(channels, dropout)
        self.dropout = nn.Dropout(dropout)
        features = self.encoder.features
        self.context = (
            nn.GRU(features, context, batch_first=True, bidirectional=True) if context else None
        )
        self.output = nn.Linear(2 * context if context else features, len(Stage))

    def forward(self, signal: Tensor) -> Tensor:
        # Scaling is a part of the model, so training and the application cannot differ in it.
        scaled = (signal / SCALE_MICROVOLTS).clamp(-MAX_SCALED, MAX_SCALED)
        batch, epochs, samples = scaled.shape
        features = self.encoder(scaled.reshape(-1, samples)).reshape(
            batch, epochs, self.encoder.features
        )
        if self.context is not None:
            features, _ = self.context(self.dropout(features))
        scores: Tensor = self.output(self.dropout(features))
        return scores
