"""The batched training path must compute the same updates as the plain one."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import campaign  # noqa: E402
from credit_coordination.datasets_v2 import DecodedCIFARDataset  # noqa: E402
from credit_coordination.experiments import (  # noqa: E402
    DeviceLoader,
    SubsetWithMetadata,
)
from credit_coordination.models import TheoryResidualMLP  # noqa: E402
from credit_coordination.objectives import (  # noqa: E402
    direct_credit_loss,
    pair_loss,
    threshold_loss,
    training_losses,
)


def plain(model, x, y, neg, method):
    """Per-block reference: one graph per block, block inputs detached."""
    local = method != "aggregate_bp"
    margins, hp, hn = model.margins(x, y, neg, detach_between=local)
    if method == "ranking_ffa":
        losses = torch.stack([pair_loss(m) for m in margins])
        return losses.sum(), losses.mean()
    if method == "threshold_ffa":
        losses = torch.stack(
            [
                threshold_loss(model.goodness(a), model.goodness(b), 2.0)
                for a, b in zip(hp, hn)
            ]
        )
        return losses.sum(), losses.mean()
    task = pair_loss(torch.stack(margins).mean(0))
    return (direct_credit_loss(margins) if local else task), task


@pytest.mark.parametrize("placement", ["post_linear", "pre_linear"])
@pytest.mark.parametrize(
    "method", ["ranking_ffa", "direct_ffa", "threshold_ffa", "aggregate_bp"]
)
def test_batched_gradients_equal_per_block_gradients(method, placement):
    torch.manual_seed(1)
    model = TheoryResidualMLP(7, 12, 27, 4, norm_placement=placement).double()
    x = torch.randn(10, 3, 3, 3, dtype=torch.float64)
    y = torch.arange(10) % 4
    neg = (y + 1) % 4
    weights = [b.weight for b in model.blocks]
    objective, loss = plain(model, x, y, neg, method)
    expected = torch.autograd.grad(objective, weights)
    good = model.stacked_goodness(x, y, neg, local=method != "aggregate_bp")
    fast_objective, fast_loss = training_losses(*good, method, 2.0)
    actual = torch.autograd.grad(fast_objective, weights)
    assert torch.allclose(fast_loss, loss, rtol=1e-12)
    for a, b in zip(actual, expected):
        assert b.abs().max() > 0
        assert torch.allclose(a, b, rtol=1e-10, atol=1e-14)


def test_device_loader_keeps_order_values_and_generator_state():
    data = np.random.default_rng(0).integers(0, 256, (50, 32, 32, 3), dtype=np.uint8)
    base = DecodedCIFARDataset(
        SimpleNamespace(data=data, targets=[i % 10 for i in range(50)]),
        (0.4, 0.5, 0.6),
        (0.2, 0.3, 0.25),
    )
    subset = SubsetWithMetadata(base, list(range(49, 4, -1)))
    g1, g2 = (torch.Generator().manual_seed(5) for _ in range(2))
    old = DataLoader(subset, batch_size=8, shuffle=True, generator=g1)
    new = DeviceLoader(subset, 8, "cpu", shuffle=True, generator=g2)
    for _ in range(2):
        pairs = list(zip(old, new, strict=True))
        assert len(pairs) == 6
        for (x, y), (fx, fy) in pairs:
            assert torch.equal(x, fx) and torch.equal(y, fy)
    assert torch.equal(g1.get_state(), g2.get_state())


def test_worker_choice_prefers_fewer_processes_and_ignores_failures():
    def row(workers, rate):
        return {"workers": workers, "mps": False, "steps_per_sec": rate}

    rows = [row(1, 100), row(4, 390), row(8, 400), row(12, 0), row(16, float("nan"))]
    assert campaign.choose_workers(rows)["workers"] == 4
    with pytest.raises(campaign.CampaignStop):
        campaign.choose_workers([row(1, 0.0)])


def test_benchmark_runs_two_processes_together():
    assert campaign.throughput(2, False, "cpu", seconds=0.5, depth=4) > 0
