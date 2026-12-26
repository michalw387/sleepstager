from pathlib import Path

import numpy as np
import pytest
import torch

from sleepstager.analysis import stage_probabilities
from sleepstager.epochs import EPOCH_SAMPLES
from sleepstager.export import Stager, export
from sleepstager.network import SleepNet


@pytest.mark.parametrize("context", [0, 4])
def test_exported_network_gives_the_same_probabilities(tmp_path: Path, context: int) -> None:
    torch.manual_seed(0)
    network = SleepNet(channels=2, context=context).eval()
    export(network, tmp_path / "model.onnx")
    # A different length than the one used for the export.
    signal = np.random.default_rng(0).normal(0, 50, (70, EPOCH_SAMPLES)).astype(np.float32)
    with torch.inference_mode():
        expected = Stager(network)(torch.from_numpy(signal)).numpy()
    np.testing.assert_allclose(
        stage_probabilities(signal, tmp_path / "model.onnx"), expected, atol=1e-5
    )
