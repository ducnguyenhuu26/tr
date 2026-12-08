"""Exact, norm-preserving transforms for matrix-valued optimizer updates.

Transforms operate on the input device; callers own optimizer state and apply
the returned tensor to the same pre-update parameter snapshot.
"""
from __future__ import annotations
import torch

def spectral_signature(update:torch.Tensor):
    mat=update.detach().reshape(update.shape[0],-1).to(torch.float64)
    if not torch.isfinite(mat).all(): raise ValueError("nonfinite update in spectrum")
    s=torch.linalg.svdvals(mat); sq=s.square(); den=sq.square().sum()
    participation=float(sq.sum().square()/den) if float(den)>0 else 0.0
    numerical=int((s>max(float(s.max())*1e-10,torch.finfo(s.dtype).eps)).sum()) if s.numel() else 0
    return {"participation_rank":participation,"numerical_rank":numerical,"singular_values":s.cpu().tolist()}


def transform_update(update: torch.Tensor, mode: str = "interpolate", *, rho: float = 0., rank: int | None = None) -> torch.Tensor:
    if update.ndim < 2:
        raise ValueError("a matrix or convolution kernel is required")
    if mode not in ("interpolate", "truncate", "flat_rank"):
        raise ValueError(f"unknown spectral mode: {mode}")
    if mode == "interpolate" and not 0 <= rho <= 1:
        raise ValueError("rho must be in [0, 1]")
    matrix=update.detach().reshape(update.shape[0],-1)
    max_rank=min(matrix.shape)
    if mode != "interpolate" and (rank is None or not 1 <= rank <= max_rank):
        raise ValueError("rank must be between 1 and the smaller matrix dimension")
    if mode == "interpolate" and rho == 0:
        return update.clone()
    work=matrix.to(torch.float64 if matrix.dtype==torch.float64 else torch.float32)
    if not torch.isfinite(work).all():
        raise ValueError("nonfinite update")
    if torch.count_nonzero(work)==0:
        return update.clone()
    u,s,vh=torch.linalg.svd(work,full_matrices=False)
    if mode == "interpolate":
        target=((1-rho)*s.square()+rho*s.square().mean()).sqrt()
    else:
        target=torch.zeros_like(s)
        if mode == "truncate":
            target[:rank]=s[:rank]
            target=target*(torch.linalg.vector_norm(s)/torch.linalg.vector_norm(target))
        else:
            target[:rank]=torch.linalg.vector_norm(s)/(rank**.5)
    return ((u*target.unsqueeze(0))@vh).reshape_as(update).to(update.dtype)

@torch.no_grad()
def spectral_optimizer_step(optimizer, parameters, rho:float, task_gradients=None,collect:bool=False):
    """Advance optimizer once, then transform only convolution-weight deltas."""
    if not 0 <= rho <= 1: raise ValueError("rho must be in [0, 1]")
    if rho==0 and not collect:
        optimizer.step(); return []
    conv=[p for p in parameters if p.ndim==4 and p.grad is not None]
    before=[p.detach().clone() for p in conv]
    optimizer.step()
    records=[]
    for index,(p,old) in enumerate(zip(conv,before)):
        delta=p.detach()-old
        applied=transform_update(delta,rho=rho); intended=old+applied
        p.copy_(intended)
        actual=p.detach()-old
        error=float(torch.linalg.vector_norm(actual-applied)); denom=max(float(torch.linalg.vector_norm(applied)),1e-30)
        if not torch.allclose(actual,applied,rtol=1e-6,atol=1e-8): raise RuntimeError("applied spectral update differs from intended transformed delta")
        raw_norm=float(torch.linalg.vector_norm(delta)); applied_norm=float(torch.linalg.vector_norm(actual))
        # A low-precision parameter cannot represent updates below its local ULP.
        # Bound only this unavoidable rounding; compare the measured update itself.
        rounding_bound=2*torch.finfo(p.dtype).eps*float(torch.linalg.vector_norm(old))/max(raw_norm,1e-30)
        norm_relative_error=abs(applied_norm-raw_norm)/max(raw_norm,1e-30)
        if norm_relative_error>max(1e-5,rounding_bound): raise RuntimeError("actual spectral update norm exceeds the parameter-dtype rounding bound")
        item={"parameter_index":index,"rho":rho,"raw_norm":raw_norm,"applied_norm":applied_norm,"norm_relative_error":norm_relative_error,"norm_relative_tolerance":max(1e-5,rounding_bound),"update_match_abs_error":error,"update_match_relative_error":error/denom,"raw_spectrum":spectral_signature(delta),"applied_spectrum":spectral_signature(actual)}
        if task_gradients is not None and index<len(task_gradients) and task_gradients[index] is not None:
            tg=task_gradients[index].detach(); raw_dir=-delta; applied_dir=-actual
            def alignment(v):
                dot=float((v.double()*tg.double()).sum()); n1=float(torch.linalg.vector_norm(v)); n2=float(torch.linalg.vector_norm(tg))
                return {"dot":dot,"cosine":dot/(n1*n2) if n1>0 and n2>0 else None}
            item["raw_task_alignment"]=alignment(raw_dir); item["applied_task_alignment"]=alignment(applied_dir)
        records.append(item)
    return records
