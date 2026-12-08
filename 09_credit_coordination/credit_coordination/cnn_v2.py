"""Objective-matched label-overlay CNN, separate from native baselines."""
from __future__ import annotations
import torch
from torch import nn
from .objectives import pair_loss,threshold_loss

_LAYOUTS={
    "cnn3":([32,64,128],{1,2}),
    "cnn6":([32,32,64,64,128,128],{2,4}),
    "cnn9":([32,32,64,64,128,128,256,256,256],{2,4,6}),
    "cnn12":([32,32,64,64,128,128,256,256,256,256,256,256],{2,4,6}),
}

class RankingCNN(nn.Module):
    """One spatial mean-square score per block; overlay is an adaptation."""
    def __init__(self,arch="cnn3",classes=10,in_channels=3,width_multiplier=1.):
        super().__init__()
        if arch not in _LAYOUTS or classes<2: raise ValueError("invalid architecture or class count")
        widths,pools=_LAYOUTS[arch]; self.classes=classes; self.arch=arch
        blocks=[]; channels=in_channels
        for i,width in enumerate(widths,1):
            out=max(1,round(width*width_multiplier))
            seq=[nn.Conv2d(channels,out,3,padding=1),nn.ReLU()]
            if i in pools: seq.append(nn.MaxPool2d(2))
            blocks.append(nn.Sequential(*seq)); channels=out
        self.blocks=nn.ModuleList(blocks)
    def overlay(self,x,labels):
        flat=x.flatten(1).clone()
        if flat.shape[1]<self.classes: raise ValueError("image too small for label overlay")
        flat[:,:self.classes]=torch.nn.functional.one_hot(labels,self.classes).to(x.dtype)
        return flat.reshape_as(x)
    def scores(self,x,labels,horizon=None):
        h=self.overlay(x,labels); scores=[]; depth=len(self.blocks)
        if horizon is not None and (horizon<1 or depth%horizon): raise ValueError("horizon must divide depth")
        for i,block in enumerate(self.blocks):
            if horizon is not None and i%horizon==0: h=h.detach()
            h=block(h); scores.append(h.square().sum(1).mean((1,2)))
        return scores
    def losses(self,x,y,neg,method="ranking_ffa",horizon=1,threshold=2.):
        if method not in ("ranking_ffa","threshold_ffa","aggregate_bp"): raise ValueError("unknown method")
        group=None if method=="aggregate_bp" else horizon
        pos=self.scores(x,y,group); bad=self.scores(x,neg,group)
        margins=[a-b for a,b in zip(pos,bad)]
        if method=="aggregate_bp": return pair_loss(torch.stack(margins).mean(0))
        if method=="threshold_ffa": return sum(threshold_loss(a,b,threshold) for a,b in zip(pos,bad))
        return sum(pair_loss(m) for m in margins)
    @torch.no_grad()
    def candidate_scores(self,x,chunk_size=10):
        result=[]
        for start in range(0,self.classes,chunk_size):
            labels=torch.arange(start,min(start+chunk_size,self.classes),device=x.device)
            xx=x[:,None].expand(-1,len(labels),*x.shape[1:]).reshape(-1,*x.shape[1:])
            yy=labels.expand(x.shape[0],-1).reshape(-1)
            score=torch.stack(self.scores(xx,yy)).mean(0).reshape(len(x),len(labels))
            result.append(score)
        return torch.cat(result,1)
