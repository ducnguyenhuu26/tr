import pytest
import torch
from credit_coordination.spectral_v2 import transform_update, spectral_optimizer_step


def test_spectral_update_norm_and_spectrum():
    torch.manual_seed(12)
    x = torch.randn(3, 2, 2, 2, dtype=torch.float64)
    assert torch.equal(transform_update(x, rho=0), x)
    flat = transform_update(x, rho=1).reshape(3, -1)
    assert torch.allclose(
        torch.linalg.svdvals(flat), torch.linalg.svdvals(flat)[0].expand(3), atol=1e-12
    )
    for mode in ("interpolate", "truncate", "flat_rank"):
        y = transform_update(x, mode, rho=0.5, rank=2)
        assert torch.allclose(
            torch.linalg.vector_norm(y),
            torch.linalg.vector_norm(x),
            rtol=1e-12,
            atol=1e-12,
        )
        if mode != "interpolate":
            assert torch.linalg.matrix_rank(y.reshape(3, -1)) == 2
    assert torch.equal(
        transform_update(torch.zeros_like(x), rho=1), torch.zeros_like(x)
    )


def test_spectral_rejects_invalid_controls():
    x = torch.ones(2, 3)
    with pytest.raises(ValueError):
        transform_update(x, rho=2)
    with pytest.raises(ValueError):
        transform_update(x, "truncate", rank=3)


def test_actual_optimizer_delta_is_transformed_and_bias_unchanged():
    torch.manual_seed(8)
    a = torch.nn.Conv2d(2, 3, 3, dtype=torch.float64)
    b = torch.nn.Conv2d(2, 3, 3, dtype=torch.float64)
    b.load_state_dict(a.state_dict())
    oa = torch.optim.Adam(a.parameters(), lr=0.01)
    ob = torch.optim.Adam(b.parameters(), lr=0.01)
    x = torch.randn(2, 2, 5, 5, dtype=torch.float64)
    before = a.weight.detach().clone()
    a(x).square().sum().backward()
    b(x).square().sum().backward()
    oa.step()
    spectral_optimizer_step(ob, b.parameters(), rho=1.0)
    da = a.weight.detach() - before
    db = b.weight.detach() - before
    assert torch.allclose(
        torch.linalg.vector_norm(da),
        torch.linalg.vector_norm(db),
        rtol=1e-10,
        atol=1e-10,
    )
    assert torch.allclose(a.bias, b.bias)
    s = torch.linalg.svdvals(db.reshape(3, -1))
    assert torch.allclose(s, s.mean().expand_as(s), rtol=1e-10, atol=1e-10)


def test_spectral_diagnostics_are_collection_only_and_include_full_partition(
    monkeypatch,
):
    torch.manual_seed(18)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(1, 2, 3, bias=True),
        torch.nn.Flatten(),
        torch.nn.Linear(8, 2),
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    x = torch.randn(3, 1, 4, 4)
    y = torch.tensor([0, 1, 0])
    model(x).square().sum().backward()

    signature_calls = 0
    original = torch.linalg.svdvals

    def counted_svdvals(*args, **kwargs):
        nonlocal signature_calls
        signature_calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(torch.linalg, "svdvals", counted_svdvals)
    assert spectral_optimizer_step(optimizer, model.parameters(), 0.7) is None
    assert signature_calls == 0

    optimizer.zero_grad(set_to_none=True)
    model(x).square().sum().backward()
    result = spectral_optimizer_step(
        optimizer, model.parameters(), 0.7, collect=True, depth=2
    )
    assert signature_calls == 2
    assert result["raw_CUE"] == pytest.approx(1.0, abs=1e-6)
    assert result["raw_D"] > result["raw_O"] * 0.99
    assert result["spectral_weights"][0]["parameter_index"] == 0
    assert result["precision"] == "float32_svd_float64_scalar_reductions"


def test_zero_delta_collection_returns_undefined_cue_and_rho_zero_is_ordinary(
    monkeypatch,
):
    parameter = torch.nn.Parameter(torch.ones(2, 2, 2, 2))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    parameter.grad = torch.zeros_like(parameter)
    monkeypatch.setattr(
        "credit_coordination.spectral_v2.transform_update",
        lambda *args, **kwargs: pytest.fail("rho=0 must not transform updates"),
    )
    result = spectral_optimizer_step(optimizer, [parameter], 0.0, collect=True)
    assert result["raw_CUE"] is None
    assert result["applied_CUE"] is None
    assert torch.equal(parameter, torch.ones_like(parameter))


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="PENDING_KAGGLE_VERIFICATION: CUDA required"
)
def test_spectral_cuda_preserves_device_and_norm():
    torch.manual_seed(71)
    x = torch.randn(8, 4, 3, 3, device="cuda")
    y = transform_update(x, rho=1)
    assert y.is_cuda
    assert torch.allclose(
        torch.linalg.vector_norm(y), torch.linalg.vector_norm(x), rtol=1e-5
    )
    s = torch.linalg.svdvals(y.reshape(8, -1))
    assert torch.allclose(s, s.mean().expand_as(s), rtol=1e-5, atol=1e-5)
