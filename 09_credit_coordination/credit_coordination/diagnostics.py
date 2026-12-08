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
    if not torch.isfinite(den): return {"effective_rank":None,"zero":False,"invalid_reason":"nonfinite sample Gram","n_signals":D.shape[0],"feature_dim":D.shape[1]}
    if float(den)==0: return {"effective_rank":None,"zero":True,"invalid_reason":"zero error-signal Gram","n_signals":D.shape[0],"feature_dim":D.shape[1]}
    return {"effective_rank":float(tr.square()/den),"zero":False,"n_signals":D.shape[0],"feature_dim":D.shape[1]}

def goodness_gram(score:torch.Tensor,params:Sequence[torch.Tensor],rank_tol:float=1e-10,retain_graph:bool=False,chunk_size:int=16)->dict:
    """Exact per-score Jacobian Gram with bounded batched VJPs."""
    flat=score.reshape(-1); rows=[]
    for start in range(0,flat.numel(),max(1,int(chunk_size))):
        end=min(flat.numel(),start+max(1,int(chunk_size)))
        basis=torch.zeros((end-start,flat.numel()),dtype=flat.dtype,device=flat.device)
        basis[torch.arange(end-start,device=flat.device),torch.arange(start,end,device=flat.device)]=1
        try:
            grads=torch.autograd.grad(flat,params,grad_outputs=basis,is_grads_batched=True,retain_graph=retain_graph or end<flat.numel(),allow_unused=True)
            batch_rows=[]
            for k in range(end-start):
                batch_rows.append(torch.cat([(torch.zeros_like(p) if g is None else g[k]).reshape(-1) for p,g in zip(params,grads)]).detach().to(torch.float64))
            rows.extend(batch_rows)
        except TypeError: # Older PyTorch without is_grads_batched.
            for i in range(start,end):
                grads=torch.autograd.grad(flat[i],params,retain_graph=retain_graph or i+1<flat.numel(),allow_unused=True)
                rows.append(torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for p,g in zip(params,grads)]).detach().to(torch.float64))
    J=torch.stack(rows); H=J@J.T
    ev=torch.linalg.eigvalsh(H); tol=rank_tol*float(ev.abs().max()); positive=ev[ev>tol]
    rank=int((ev>tol).sum()); return {"eigenvalues":ev.tolist(),"rank":rank,"eig_min":float(ev.min()),"eig_min_positive":float(positive.min()) if positive.numel() else None,"eig_max":float(ev.max()),"condition_number":float(ev.max()/positive.min()) if rank==len(ev) and rank else math.inf,"rank_tolerance":rank_tol}

def aggregate_diagnostics(model,x,y_pos,y_neg,local_kind="ranking",threshold=2.0,gradient_kind="actual_local",goodness_pairs=2):
    """Compute same-state full b and isolated local g,d for ordered theory blocks."""
    was_training=model.training; model.eval(); L=len(model.blocks)
    try:
        m,hp,hn=model.margins(x,y_pos,y_neg,False); ml,hpl,hnl=model.margins(x,y_pos,y_neg,True)
        for a,b in zip(hp,hpl):
            if not torch.allclose(a,b,rtol=1e-5,atol=1e-6): raise RuntimeError("full and detached diagnostic forwards differ")
        for a,b in zip(hn,hnl):
            if not torch.allclose(a,b,rtol=1e-5,atol=1e-6): raise RuntimeError("full and detached negative forwards differ")
        mbar=torch.stack(m).mean(0); task=pair_loss(mbar)
        params=[model.block_parameters(j) if hasattr(model,"block_parameters") else list(b.parameters()) for j,b in enumerate(model.blocks)]
        b=torch.autograd.grad(task,[p for ps in params for p in ps],retain_graph=True,allow_unused=True)
        b=[tuple((torch.zeros_like(p) if grad is None else grad).detach() for p,grad in zip(ps,b[sum(len(q) for q in params[:j]):sum(len(q) for q in params[:j+1])])) for j,ps in enumerate(params)]
        s=pair_residual(mbar)
        local=[]; direct=[]; rank_rows=[]; grams=[]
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
            if goodness_pairs>0:
                count=min(int(goodness_pairs),len(x))
                raw_scores=torch.cat([model.goodness(hpl[j][:count]),model.goodness(hnl[j][:count])])
                grams.append(goodness_gram(raw_scores,ps,retain_graph=True))
            else: grams.append(None)
            dl=torch.autograd.grad((s*mj).sum(),ps,retain_graph=j<L-1,allow_unused=True)
            source_grad=b[j] if gradient_kind=="actual_bp" else gl
            local.append(tuple((torch.zeros_like(p) if v is None else v).detach() for p,v in zip(ps,source_grad)))
            direct.append(tuple((torch.zeros_like(p) if v is None else v).detach() for p,v in zip(ps,dl)))
        p=[tuple(L*v for v in block) for block in b]
        result=balance_from_gradients(p,local,direct)
        undefined=[r for r in rank_rows if r["error_effective_rank"] is None]
        elc=None if undefined else sum(r["error_effective_rank"]-1 for r in rank_rows)
        result.ELC=elc; result.ELC_per_layer=elc/L if elc is not None else None; result.zero_error_layers=sum(bool(r.get("zero_error_gram")) for r in rank_rows)
        result.ELC_valid=not undefined; result.ELC_invalid_reason="; ".join(r.get("invalid_reason") or "undefined layer error rank" for r in undefined) or None
        for row,signal,gram in zip(result.layers,rank_rows,grams):
            row.update(signal)
            if gram is None:
                row.update({"goodness_gram_rank":None,"eig_min":None,"eig_min_positive":None,"eig_max":None,"condition_number":None,"gram_subset_size":0,"gram_reason":"disabled by config"})
            else:
                row.update({"goodness_gram_rank":gram["rank"],"eig_min":gram["eig_min"],"eig_min_positive":gram["eig_min_positive"],"eig_max":gram["eig_max"],"condition_number":gram["condition_number"],"gram_subset_size":2*min(int(goodness_pairs),len(x)),"rank_tolerance":gram["rank_tolerance"],"gram_reason":"exact per-score parameter Jacobian Gram on selected diagnostic pairs"})
        result.layers_metadata={"objective":"mean-layer paired ranking","local_objective":local_kind,"gradient_kind":gradient_kind,"mode":"eval","goodness":"sum of squared hidden activations","block_definition":"ordered trainable block parameters; trainable stem assigned to block zero","elc":"uncentered sample Gram D D^T/N participation ratio"}
        return result
    finally: model.train(was_training)

def grouped_cnn_diagnostics(model,x,y_pos,y_neg,method="ranking_ffa",threshold=2.0,horizon=1,goodness_pairs=0):
    """Audit executed grouped gradients and activation errors without mislabeling them strict-local."""
    was_training=model.training; model.eval(); L=len(model.blocks)
    if horizon<1 or L%horizon: raise ValueError("horizon must divide physical block count")
    try:
        hp=model.forward_chain(x,y_pos,horizon=horizon); hn=model.forward_chain(x,y_neg,horizon=horizon)
        margins=[model.goodness(a)-model.goodness(b) for a,b in zip(hp,hn)]
        strict_hp=model.forward_chain(x,y_pos,horizon=1); strict_hn=model.forward_chain(x,y_neg,horizon=1)
        def local_loss(i,pp,nn):
            gp=model.goodness(pp[i]); gn=model.goodness(nn[i])
            return threshold_loss(gp,gn,threshold) if method=="threshold_ffa" else pair_loss(gp-gn)
        executed_losses=[local_loss(i,hp,hn) for i in range(L)]
        strict_losses=[local_loss(i,strict_hp,strict_hn) for i in range(L)]
        full_hp=model.forward_chain(x,y_pos,horizon=None); full_hn=model.forward_chain(x,y_neg,horizon=None)
        full_margins=[model.goodness(a)-model.goodness(b) for a,b in zip(full_hp,full_hn)]
        task=pair_loss(torch.stack(full_margins).mean(0)); params=[model.block_parameters(j) if hasattr(model,"block_parameters") else list(model.blocks[j].parameters()) for j in range(L)]
        flat=[p for ps in params for p in ps]; raw=torch.autograd.grad(task,flat,retain_graph=True,allow_unused=True)
        b=[]; pos=0
        for ps in params:
            b.append(tuple((torch.zeros_like(p) if g is None else g).detach() for p,g in zip(ps,raw[pos:pos+len(ps)]))); pos+=len(ps)
        g=[None]*L; strict=[None]*L; layers=[None]*L
        for group_id,start in enumerate(range(0,L,horizon)):
            indices=list(range(start,start+horizon)); group_loss=sum(executed_losses[i] for i in indices)
            ps=[p for i in indices for p in params[i]]; got=torch.autograd.grad(group_loss,ps,retain_graph=True,allow_unused=True); pos=0
            for i in indices:
                blockp=params[i]; gs=got[pos:pos+len(blockp)]; pos+=len(blockp)
                g[i]=tuple((torch.zeros_like(p) if v is None else v).detach() for p,v in zip(blockp,gs))
                sg=torch.autograd.grad(strict_losses[i],blockp,retain_graph=True,allow_unused=True)
                strict[i]=tuple((torch.zeros_like(p) if v is None else v).detach() for p,v in zip(blockp,sg))
                egp,egn=torch.autograd.grad(group_loss,(hp[i],hn[i]),retain_graph=True,allow_unused=True)
                if egp is None: egp=torch.zeros_like(hp[i])
                if egn is None: egn=torch.zeros_like(hn[i])
                er=effective_rank(torch.cat([egp.detach().reshape(len(x),-1),egn.detach().reshape(len(x),-1)],dim=0))
                if goodness_pairs>0:
                    n=min(int(goodness_pairs),len(x)); score_pair=torch.cat([model.goodness(strict_hp[i][:n]),model.goodness(strict_hn[i][:n])])
                    gram=goodness_gram(score_pair,params[i],retain_graph=True,chunk_size=int(max(1,min(16,goodness_pairs*2))))
                    gram_meta={"goodness_gram_rank":gram["rank"],"eig_min":gram["eig_min"],"eig_min_positive":gram["eig_min_positive"],"eig_max":gram["eig_max"],"condition_number":gram["condition_number"],"gram_subset_size":2*n,"rank_tolerance":gram["rank_tolerance"],"gram_reason":"exact per-score parameter Jacobian Gram on fixed selected diagnostic examples"}
                else: gram_meta={"goodness_gram_rank":None,"eig_min":None,"eig_min_positive":None,"eig_max":None,"condition_number":None,"gram_subset_size":0,"gram_reason":"disabled by config"}
                def grad_norm(values): return float(torch.linalg.vector_norm(torch.cat([v.detach().reshape(-1).double() for v in values])))
                layers[i]={"layer_id":i+1,"group_id":group_id,"gradient_kind":"executed_grouped_local","executed_gradient_norm":grad_norm(g[i]),"full_task_gradient_norm":grad_norm(b[i]),"strict_local_gradient_norm":grad_norm(strict[i]),"error_effective_rank":er["effective_rank"],"ELC_invalid_reason":er.get("invalid_reason"),"zero_error_gram":er["zero"],"n_error_signals":er["n_signals"],"activation_dim":er["feature_dim"],**gram_meta}
        if horizon==1:
            base=aggregate_diagnostics(model,x,y_pos,y_neg,local_kind="threshold" if method=="threshold_ffa" else "ranking",threshold=threshold,gradient_kind="actual_bp" if method=="aggregate_bp" else "actual_local",goodness_pairs=0)
            return {"D":base.D,"O":base.O,"CUE":base.CUE,"B":base.B,"Q":base.Q,"V":base.V,"X":base.X,"ELC":base.ELC,"ELC_valid":base.ELC_valid,"ELC_invalid_reason":base.ELC_invalid_reason,"balance_error_scaled":base.balance_error_scaled,"valid":base.valid,"invalid_reason":base.invalid_reason,"layers":[{**a,**b} for a,b in zip(base.layers,layers)],"strict_local_layers":[{"layer_id":i+1,"gradient_kind":"strict_local_counterfactual","gradient_norm":float(torch.sqrt(sum((v.double().square().sum() for v in block),torch.zeros((),device=x.device,dtype=torch.float64))))} for i,block in enumerate(strict)],"gradient_kind":"executed_grouped_local","objective":"sum of threshold losses" if method=="threshold_ffa" else "sum of paired ranking losses"}
        p=[[v*L for v in block] for block in b]
        def dot(a,q): return sum((u.reshape(-1).double()@v.reshape(-1).double() for u,v in zip(a,q)),torch.zeros((),device=x.device,dtype=torch.float64))
        def norm(a): return dot(a,a).clamp_min(0).sqrt()
        D=sum((dot(a,q) for a,q in zip(p,g)),torch.zeros((),device=x.device,dtype=torch.float64)); O=sum((norm(a)*norm(q) for a,q in zip(p,g)),torch.zeros_like(D))
        valid=bool(torch.isfinite(O)) and float(O)>0; elc_vals=[z["error_effective_rank"] for z in layers]; elc_valid=all(v is not None for v in elc_vals)
        elc=sum(v-1. for v in elc_vals) if elc_valid else None
        return {"D":float(D),"O":float(O),"CUE":float(D/O) if valid else None,"B":None,"Q":None,"V":None,"X":None,"ELC":elc,"ELC_valid":elc_valid,"ELC_invalid_reason":None if elc_valid else "one or more grouped activation error Grams have undefined rank","balance_error_scaled":None,"valid":valid,"invalid_reason":None if valid else "O is zero/nonfinite; CUE undefined","layers":layers,"strict_local_layers":[{"layer_id":i+1,"gradient_kind":"strict_local_counterfactual","gradient_norm":float(norm(z))} for i,z in enumerate(strict)],"gradient_kind":"executed_grouped_local","objective":"sum of grouped threshold losses" if method=="threshold_ffa" else "sum of grouped paired ranking losses","balance_reason":"B/Q/V/X and closure are null; generalized grouped decomposition is not asserted"}
    finally: model.train(was_training)

