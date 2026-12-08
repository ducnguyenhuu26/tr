from __future__ import annotations
import math
from typing import Sequence
import torch
from .balance import balance_from_gradients
from .objectives import pair_loss,pair_residual,threshold_loss

def effective_rank(signals:torch.Tensor)->dict:
    """Uncentered sample Gram participation ratio, signals [N, flattened activation]."""
    D=signals.reshape(signals.shape[0],-1).to(torch.float64)
    K=D@D.T
    tr=torch.trace(K); den=(K*K).sum()
    if float(den)==0: return {"effective_rank":None,"zero":True,"n_signals":D.shape[0],"feature_dim":D.shape[1]}
    return {"effective_rank":float(tr.square()/den),"zero":False,"n_signals":D.shape[0],"feature_dim":D.shape[1]}

def goodness_gram(score:torch.Tensor,params:Sequence[torch.Tensor],rank_tol:float=1e-10)->dict:
    """Exact per-score Jacobian Gram for tiny diagnostic batches only."""
    rows=[]
    for i in range(score.numel()):
        grads=torch.autograd.grad(score.reshape(-1)[i],params,retain_graph=i+1<score.numel(),allow_unused=True)
        rows.append(torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p,g in zip(params,grads)]).detach().to(torch.float64))
    J=torch.stack(rows); H=J@J.T
    ev=torch.linalg.eigvalsh(H); tol=rank_tol*max(float(ev.abs().max()),1.0); positive=ev[ev>tol]
    rank=int((ev>tol).sum()); return {"eigenvalues":ev.tolist(),"rank":rank,"eig_min":float(ev.min()),"eig_min_positive":float(positive.min()) if positive.numel() else None,"eig_max":float(ev.max()),"condition_number":float(ev.max()/positive.min()) if rank==len(ev) and rank else math.inf,"rank_tolerance":rank_tol}

def aggregate_diagnostics(model,x,y_pos,y_neg,local_kind="ranking",threshold=2.0,gradient_kind="actual_local"):
    """Compute same-state full b and isolated local g,d for ordered theory blocks."""
    was_training=model.training; model.eval(); L=len(model.blocks)
    try:
        m,hp,hn=model.margins(x,y_pos,y_neg,False); ml,hpl,hnl=model.margins(x,y_pos,y_neg,True)
        for a,b in zip(hp,hpl):
            if not torch.allclose(a,b,rtol=1e-5,atol=1e-6): raise RuntimeError("full and detached diagnostic forwards differ")
        for a,b in zip(hn,hnl):
            if not torch.allclose(a,b,rtol=1e-5,atol=1e-6): raise RuntimeError("full and detached negative forwards differ")
        mbar=torch.stack(m).mean(0); task=pair_loss(mbar)
        params=[list(b.parameters()) for b in model.blocks]
        b=torch.autograd.grad(task,[p for ps in params for p in ps],retain_graph=True,allow_unused=True)
        b=[tuple((torch.zeros_like(p) if grad is None else grad).detach() for p,grad in zip(ps,b[sum(len(q) for q in params[:j]):sum(len(q) for q in params[:j+1])])) for j,ps in enumerate(params)]
        s=pair_residual(mbar)
        local=[]; direct=[]; rank_rows=[]
        for j,mj in enumerate(ml):
            if local_kind=="ranking": loss=pair_loss(mj)
            elif local_kind=="threshold": loss=threshold_loss(model.goodness(hpl[j]),model.goodness(hnl[j]),threshold)
            else: raise ValueError(f"unknown local objective {local_kind}")
            # Signal diversity uses independent activation covectors, not parameter gradients.
            rank_loss=task if gradient_kind=="actual_bp" else loss
            act_pos,act_neg=(hp[j],hn[j]) if gradient_kind=="actual_bp" else (hpl[j],hnl[j])
            delta_pos,delta_neg=torch.autograd.grad(rank_loss,(act_pos,act_neg),retain_graph=True,allow_unused=False)
            er=effective_rank(torch.cat([delta_pos.detach().reshape(delta_pos.shape[0],-1),delta_neg.detach().reshape(delta_neg.shape[0],-1)],dim=0))
            rank_rows.append({"layer_id":j+1,"error_effective_rank":er["effective_rank"],"zero_error_gram":er["zero"],"n_error_signals":er["n_signals"],"activation_dim":er["feature_dim"],"elc_definition":"native_bp_task" if gradient_kind=="actual_bp" else f"actual_{local_kind}_local_loss"})
            ps=params[j]
            gl=torch.autograd.grad(loss,ps,retain_graph=True,allow_unused=True)
            dl=torch.autograd.grad((s*mj).sum(),ps,retain_graph=j<L-1,allow_unused=True)
            source_grad=b[j] if gradient_kind=="actual_bp" else gl
            local.append(tuple((torch.zeros_like(p) if v is None else v).detach() for p,v in zip(ps,source_grad)))
            direct.append(tuple((torch.zeros_like(p) if v is None else v).detach() for p,v in zip(ps,dl)))
        p=[tuple(L*v for v in block) for block in b]
        result=balance_from_gradients(p,local,direct)
        elc=sum((r["error_effective_rank"]-1) for r in rank_rows if r["error_effective_rank"] is not None)
        result.ELC=elc; result.ELC_per_layer=elc/L; result.zero_error_layers=sum(bool(r["zero_error_gram"]) for r in rank_rows)
        for row,signal in zip(result.layers,rank_rows):
            row.update(signal)
            row.update({"goodness_gram_rank":None,"eig_min":None,"eig_min_positive":None,"eig_max":None,"condition_number":None,"gram_subset_size":0,"gram_reason":"production exact blockwise goodness Gram disabled; exact tiny-batch routine is available and tested"})
        result.layers_metadata={"objective":"mean-layer paired ranking","local_objective":local_kind,"gradient_kind":gradient_kind,"mode":"eval","goodness":"sum of squared hidden activations","block_definition":"each residual Linear weight; stem and label embedding excluded","elc":"uncentered sample Gram D D^T/N participation ratio"}
        return result
    finally: model.train(was_training)

