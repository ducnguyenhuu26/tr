import torch
from credit_coordination.cnn_v2 import RankingCNN


def test_cnn_objectives_update_and_candidate_chunks():
    torch.set_num_threads(1)
    torch.manual_seed(9)
    model = RankingCNN("cnn3", classes=3, width_multiplier=0.125)
    x = torch.randn(2, 3, 8, 8)
    y = torch.tensor([0, 1])
    neg = torch.tensor([1, 2])
    for method in ("ranking_ffa", "threshold_ffa", "aggregate_bp"):
        opt = torch.optim.SGD(model.parameters(), lr=0.001)
        before = model.blocks[0][0].weight.detach().clone()
        opt.zero_grad()
        model.losses(x, y, neg, method).backward()
        opt.step()
        assert not torch.equal(before, model.blocks[0][0].weight)
    assert torch.allclose(
        model.candidate_scores(x, 1), model.candidate_scores(x, 3), atol=1e-6
    )


def test_cnn_strict_boundary_blocks_downstream_gradient():
    torch.set_num_threads(1)
    model = RankingCNN("cnn3", classes=3, width_multiplier=0.125)
    x = torch.randn(2, 3, 8, 8)
    y = torch.tensor([0, 1])
    score = model.scores(x, y, horizon=1)[-1].sum()
    grad = torch.autograd.grad(
        score, list(model.blocks[0].parameters()), allow_unused=True
    )
    assert all(g is None for g in grad)


def test_all_registered_cnn_and_resnet_adapters_execute_optimizer_step():
    torch.set_num_threads(1)
    expected = {
        "cnn3": 3,
        "cnn6": 6,
        "cnn9": 9,
        "cnn12": 12,
        "residual_cnn": 3,
        "resnet18": 8,
        "resnet56": 27,
    }
    for arch, depth in expected.items():
        model = RankingCNN(arch, classes=3, width_multiplier=0.125, residual_blocks=3)
        assert len(model.blocks) == depth
        x = torch.randn(2, 3, 16, 16)
        y = torch.tensor([0, 1])
        neg = torch.tensor([1, 2])
        opt = torch.optim.SGD(model.parameters(), lr=1e-4)
        before = next(model.parameters()).detach().clone()
        opt.zero_grad(set_to_none=True)
        loss = model.losses(x, y, neg, "ranking_ffa")
        loss.backward()
        opt.step()
        assert torch.isfinite(loss) and not torch.equal(
            before, next(model.parameters())
        )
        assert model.candidate_scores(x, chunk_size=2).shape == (2, 3)
