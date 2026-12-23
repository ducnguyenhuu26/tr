from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F


class TheoryResidualMLP(nn.Module):
    """Fixed-width scaled chain; ``post_linear`` is GELU(LN(Wx)), the primary protocol."""

    def __init__(
        self,
        depth: int,
        width: int = 128,
        input_dim: int = 3072,
        classes: int = 10,
        eps: float = 1e-5,
        norm_placement: str = "post_linear",
        label_embedding_norm: float = 1.0,
        residual_exponent: float = 1.0,
    ):
        super().__init__()
        if depth < 1 or width < 2:
            raise ValueError("depth must be >=1 and width >=2")
        if norm_placement not in ("post_linear", "pre_linear"):
            raise ValueError("norm_placement must be 'post_linear' or 'pre_linear'")
        if label_embedding_norm <= 0:
            raise ValueError("label_embedding_norm must be positive")
        self.depth, self.width, self.eps = depth, width, eps
        # Branches are divided by L**exponent; 1 is the inverse-depth scaling of the paper.
        self.residual_exponent = float(residual_exponent)
        self.residual_divisor = (
            depth if residual_exponent == 1 else depth**self.residual_exponent
        )
        self.norm_placement = norm_placement
        self.label_embedding_norm = float(label_embedding_norm)
        self.stem = nn.Linear(input_dim, width)
        self.label = nn.Embedding(classes, width)
        with torch.no_grad():
            self.label.weight.copy_(
                F.normalize(self.label.weight, dim=1) * self.label_embedding_norm
            )
        self.norms = nn.ModuleList(
            [
                nn.LayerNorm(width, elementwise_affine=False, eps=eps)
                for _ in range(depth)
            ]
        )
        self.blocks = nn.ModuleList(
            [nn.Linear(width, width, bias=False) for _ in range(depth)]
        )

    def forward_chain(
        self, x: torch.Tensor, y: torch.Tensor, detach_between: bool = False
    ):
        h = self.stem(x.flatten(1)) + self.label(y)
        outs = []
        for norm, block in zip(self.norms, self.blocks):
            source = h.detach() if detach_between else h
            # Detach the skip and branch from the same source for strict local training.
            if self.norm_placement == "post_linear":
                branch = F.gelu(norm(block(source)))
            else:
                branch = F.gelu(block(norm(source)))
            h = source + branch / self.residual_divisor
            outs.append(h)
        return outs

    def goodness(self, h: torch.Tensor) -> torch.Tensor:
        return h.square().sum(-1)

    def stacked_goodness(self, x, y_pos, y_neg, local: bool):
        """Goodness of all blocks as two ``[L, B]`` tensors (positive, negative).

        With ``local=True`` block inputs are detached, exactly as in
        ``forward_chain(detach_between=True)``. The inputs are found without a
        graph, and all blocks are then evaluated in one batched product, so the
        backward pass costs a constant number of kernels instead of O(L).
        """
        with torch.no_grad():  # stem and label embedding are fixed
            base = self.stem(x.flatten(1))
            h = torch.cat((base + self.label(y_pos), base + self.label(y_neg)))
        post = self.norm_placement == "post_linear"
        if local:
            sources = []
            with torch.no_grad():
                for norm, block in zip(self.norms, self.blocks):
                    sources.append(h)
                    z = norm(block(h)) if post else block(norm(h))
                    h = h + F.gelu(z) / self.residual_divisor
            source = torch.stack(sources)
            weight = torch.stack([block.weight for block in self.blocks]).mT
            norm = self.norms[0]  # affine-free and identical in every block
            z = norm(source @ weight) if post else norm(source) @ weight
            states = source + F.gelu(z) / self.residual_divisor
        else:
            outs = []
            for norm, block in zip(self.norms, self.blocks):
                z = norm(block(h)) if post else block(norm(h))
                h = h + F.gelu(z) / self.residual_divisor
                outs.append(h)
            states = torch.stack(outs)
        good = self.goodness(states)
        return good[:, : len(x)], good[:, len(x) :]

    def margins(
        self,
        x: torch.Tensor,
        y_pos: torch.Tensor,
        y_neg: torch.Tensor,
        detach_between: bool = False,
        *,
        concatenate: bool = True,
    ):
        if concatenate:
            combined = self.forward_chain(
                torch.cat((x, x), dim=0),
                torch.cat((y_pos, y_neg), dim=0),
                detach_between,
            )
            hp = [activation[: len(x)] for activation in combined]
            hn = [activation[len(x) :] for activation in combined]
        else:
            hp = self.forward_chain(x, y_pos, detach_between)
            hn = self.forward_chain(x, y_neg, detach_between)
        return [self.goodness(a) - self.goodness(b) for a, b in zip(hp, hn)], hp, hn

    def candidate_scores(self, x: torch.Tensor, chunk_size: int = 128) -> torch.Tensor:
        """Mean goodness per candidate label, evaluated in bounded chunks."""
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        device = x.device
        classes = self.label.num_embeddings
        base = self.stem(x.flatten(1))
        scores = []
        for start in range(0, classes, chunk_size):
            labels = torch.arange(
                start, min(start + chunk_size, classes), device=device
            )
            hidden = (base[:, None] + self.label(labels)[None]).flatten(0, 1)
            score_sum = hidden.new_zeros(hidden.shape[0])
            for norm, block in zip(self.norms, self.blocks):
                branch = F.gelu(norm(block(hidden)))
                hidden = hidden + branch / self.residual_divisor
                score_sum.add_(self.goodness(hidden))
            scores.append((score_sum / self.depth).reshape(x.shape[0], -1))
        return torch.cat(scores, dim=1)


class CircleBlock(nn.Module):
    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.weight = nn.Parameter(weight.clone())

    def forward(self, z, y, L):
        return z + self.weight @ y / L


def make_circle(depth: int, device="cpu", dtype=torch.float64):
    if depth < 2:
        raise ValueError("circle depth must be at least 2")
    z0 = torch.tensor([1.0, 0.0], device=device, dtype=dtype)
    blocks = []
    zs = [z0]
    for j in range(1, depth + 1):
        z = torch.tensor(
            [
                torch.cos(torch.tensor(2 * torch.pi * j / depth, dtype=dtype)),
                torch.sin(torch.tensor(2 * torch.pi * j / depth, dtype=dtype)),
            ],
            device=device,
            dtype=dtype,
        )
        W = depth * (z - zs[-1]).unsqueeze(1).expand(2, 2).clone()
        blocks.append(CircleBlock(W))
        zs.append(z)
    return blocks, zs
