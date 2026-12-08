import math
import torch
from credit_coordination.verification import circle_case,v2_smoke,v3_profiles
from credit_coordination.balance import balance_from_gradients
from credit_coordination.diagnostics import effective_rank
from credit_coordination.models import TheoryResidualMLP
from credit_coordination.diagnostics import aggregate_diagnostics
from credit_coordination.objectives import pair_loss
from credit_coordination.experiments import execute_job,run_id

def test_circle_autograd_depth_4():
    r=circle_case(4)
    assert math.isclose(r["CUE"],r["expected_CUE"],rel_tol=1e-8,abs_tol=1e-10)
    assert math.isclose(r["ELC_per_layer"],.6,rel_tol=1e-8,abs_tol=1e-10)
    assert r["max_H_error"]<1e-10

def test_v2_derivative_and_balance():
    assert v2_smoke()["status"]=="PASS"

def test_v3_profile_checks():
    assert v3_profiles()["status"]=="PASS"

def test_zero_denominator_and_negative_cue():
    z=(torch.zeros(2,dtype=torch.float64),)
    result=balance_from_gradients([z],[z],[z])
    assert result.CUE is None and not result.valid and result.invalid_reason
    p=(torch.tensor([1.],dtype=torch.float64),); g=(torch.tensor([-1.],dtype=torch.float64),); d=(torch.tensor([0.],dtype=torch.float64),)
    result=balance_from_gradients([p],[g],[d]); assert result.CUE==-1

def test_elc_uses_uncentered_sample_gram():
    x=torch.tensor([[1.,0.],[0.,1.],[1.,1.]],dtype=torch.float64)
    r=effective_rank(x)["effective_rank"]; k=x@x.T
    expected=float(torch.trace(k)**2/(k*k).sum())
    assert math.isclose(r,expected,rel_tol=1e-12,abs_tol=1e-12)

def test_diagnostics_do_not_change_mode_parameters_or_rng():
    torch.manual_seed(71); model=TheoryResidualMLP(2,6,input_dim=12,classes=3).double().train()
    x=torch.randn(4,3,2,2,dtype=torch.float64); y=torch.tensor([0,1,2,0]); neg=torch.tensor([1,2,0,2])
    before={k:v.clone() for k,v in model.state_dict().items()}; rng=torch.get_rng_state().clone(); mode=model.training
    result=aggregate_diagnostics(model,x,y,neg)
    assert model.training==mode
    assert torch.equal(rng,torch.get_rng_state())
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in before.items())
    assert result.balance_error_scaled<1e-10

def test_training_path_unchanged_by_diagnostics_between_updates():
    def run(with_diagnostics):
        torch.manual_seed(5); model=TheoryResidualMLP(2,5,input_dim=12,classes=3).double()
        opt=torch.optim.SGD(model.blocks.parameters(),lr=.003)
        x=torch.randn(4,3,2,2,dtype=torch.float64); y=torch.tensor([0,1,2,0]); neg=torch.tensor([1,2,0,2])
        states=[]
        for n in range(2):
            m,_,_=model.margins(x,y,neg,detach_between=True); opt.zero_grad(set_to_none=True)
            for block,margin in zip(model.blocks,m):
                grads=torch.autograd.grad(pair_loss(margin),list(block.parameters()),retain_graph=True)
                for p,g in zip(block.parameters(),grads): p.grad=g.detach()
            opt.step(); states.append([p.detach().clone() for p in model.blocks.parameters()])
            if with_diagnostics and n==0: aggregate_diagnostics(model,x,y,neg)
        return states,torch.get_rng_state().clone()
    baseline,rng0=run(False); diagnosed,rng1=run(True)
    assert all(torch.equal(a,b) for aa,bb in zip(baseline,diagnosed) for a,b in zip(aa,bb))
    assert torch.equal(rng0,rng1)

def test_epoch_boundary_interrupt_resume_matches_uninterrupted(tmp_path):
    cfg={"protocol":"smoke","dataset":"synthetic","methods":["ranking_ffa"],"depths":[2],"seeds":[4],"epochs":3,"width":6,"batch_size":4,"lr":.002,"smoke_examples":8}
    job={"protocol":"smoke","dataset":"synthetic","method":"ranking_ffa","depth":2,"seed":4,"epochs":3,"width":6,"batch_size":4,"lr":.002,"threshold":2.0,"optimizer":"SGD","goodness":"sum squared activation","objective":"mean-layer aggregate ranking","lr_scaling":"fixed","data_split":"synthetic smoke"}
    job["run_id"]=run_id(job,"test")
    full=execute_job(job,cfg,None,tmp_path/"full","cpu")
    stopped=execute_job(job,cfg,None,tmp_path/"resumed","cpu",max_hours=120/3600)
    assert stopped["status"]=="pending_budget" and stopped["completed_epochs"]==1
    resumed=execute_job(job,cfg,None,tmp_path/"resumed","cpu",resume=True)
    assert resumed["status"]=="ok" and resumed["completed_epochs"]==3
    a=torch.load(tmp_path/"full"/"runs"/job["run_id"]/"checkpoint.pt",map_location="cpu",weights_only=False)
    b=torch.load(tmp_path/"resumed"/"runs"/job["run_id"]/"checkpoint.pt",map_location="cpu",weights_only=False)
    assert all(torch.equal(a["model"][k],b["model"][k]) for k in a["model"])
    assert a["step"]==b["step"]
