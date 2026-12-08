import pytest
import torch
from credit_coordination.spectral_v2 import transform_update


def test_spectral_update_norm_and_spectrum():
    torch.manual_seed(12)
    x=torch.randn(3,2,2,2,dtype=torch.float64)
    assert torch.equal(transform_update(x,rho=0),x)
    flat=transform_update(x,rho=1).reshape(3,-1)
    assert torch.allclose(torch.linalg.svdvals(flat),torch.linalg.svdvals(flat)[0].expand(3),atol=1e-12)
    for mode in ("interpolate","truncate","flat_rank"):
        y=transform_update(x,mode,rho=.5,rank=2)
        assert torch.allclose(torch.linalg.vector_norm(y),torch.linalg.vector_norm(x),rtol=1e-12,atol=1e-12)
        if mode!="interpolate": assert torch.linalg.matrix_rank(y.reshape(3,-1))==2
    assert torch.equal(transform_update(torch.zeros_like(x),rho=1),torch.zeros_like(x))


def test_spectral_rejects_invalid_controls():
    x=torch.ones(2,3)
    with pytest.raises(ValueError): transform_update(x,rho=2)
    with pytest.raises(ValueError): transform_update(x,"truncate",rank=3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="PENDING_KAGGLE_VERIFICATION: CUDA required")
def test_spectral_cuda_preserves_device_and_norm():
    torch.manual_seed(71)
    x=torch.randn(8,4,3,3,device="cuda")
    y=transform_update(x,rho=1)
    assert y.is_cuda
    assert torch.allclose(torch.linalg.vector_norm(y),torch.linalg.vector_norm(x),rtol=1e-5)
    s=torch.linalg.svdvals(y.reshape(8,-1))
    assert torch.allclose(s,s.mean().expand_as(s),rtol=1e-5,atol=1e-5)
