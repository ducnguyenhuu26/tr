import torch
from credit_coordination.cnn_v2 import RankingCNN

def test_cnn_objectives_update_and_candidate_chunks():
    torch.set_num_threads(1)
    torch.manual_seed(9)
    model=RankingCNN("cnn3",classes=3,width_multiplier=.125)
    x=torch.randn(2,3,8,8); y=torch.tensor([0,1]); neg=torch.tensor([1,2])
    for method in ("ranking_ffa","threshold_ffa","aggregate_bp"):
        opt=torch.optim.SGD(model.parameters(),lr=.001)
        before=model.blocks[0][0].weight.detach().clone()
        opt.zero_grad(); model.losses(x,y,neg,method).backward(); opt.step()
        assert not torch.equal(before,model.blocks[0][0].weight)
    assert torch.allclose(model.candidate_scores(x,1),model.candidate_scores(x,3),atol=1e-6)

def test_cnn_strict_boundary_blocks_downstream_gradient():
    torch.set_num_threads(1)
    model=RankingCNN("cnn3",classes=3,width_multiplier=.125)
    x=torch.randn(2,3,8,8); y=torch.tensor([0,1])
    score=model.scores(x,y,horizon=1)[-1].sum()
    grad=torch.autograd.grad(score,list(model.blocks[0].parameters()),allow_unused=True)
    assert all(g is None for g in grad)
