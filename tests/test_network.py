import pytest
import torch

from sleepstager.epochs import EPOCH_SAMPLES
from sleepstager.network import SleepNet
from sleepstager.stages import Stage


def small(context: int) -> SleepNet:
    torch.manual_seed(0)
    return SleepNet(channels=2, context=context).eval()


@pytest.mark.parametrize("context", [0, 4])
def test_every_epoch_gets_a_score_for_each_stage(context: int) -> None:
    scores = small(context)(torch.randn(2, 7, EPOCH_SAMPLES))
    assert scores.shape == (2, 7, len(Stage))


@pytest.mark.parametrize(("context", "neighbours_matter"), [(0, False), (4, True)])
def test_only_the_context_network_looks_at_neighbours(
    context: int, neighbours_matter: bool
) -> None:
    model = small(context)
    signal = torch.randn(1, 5, EPOCH_SAMPLES) * 50
    changed = signal.clone()
    changed[0, 4] = 0
    same = torch.allclose(model(signal)[0, 2], model(changed)[0, 2], atol=1e-7)
    assert same is not neighbours_matter


def test_artefacts_are_cut_to_a_limit() -> None:
    model = small(0)
    signal = torch.full((1, 1, EPOCH_SAMPLES), 1e6)
    assert torch.equal(model(signal), model(signal * 1000))
