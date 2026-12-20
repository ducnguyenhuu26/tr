"""Objective-matched label-overlay CNN, separate from native baselines."""

from __future__ import annotations
import torch
from torch import nn
from .objectives import direct_credit_loss, pair_loss, threshold_loss

_LAYOUTS = {
    "cnn3": ([32, 64, 128], {1, 2}),
    "cnn6": ([32, 32, 64, 64, 128, 128], {2, 4}),
    "cnn9": ([32, 32, 64, 64, 128, 128, 256, 256, 256], {2, 4, 6}),
    "cnn12": ([32, 32, 64, 64, 128, 128, 256, 256, 256, 256, 256, 256], {2, 4, 6}),
}


def physical_block_count(architecture: str, residual_blocks: int = 6) -> int:
    if architecture in _LAYOUTS:
        return len(_LAYOUTS[architecture][0])
    if architecture == "residual_cnn":
        if residual_blocks < 1:
            raise ValueError("residual_blocks must be positive")
        return int(residual_blocks)
    if architecture == "resnet18":
        return 8
    if architecture == "resnet56":
        return 27
    raise ValueError(f"unknown architecture: {architecture}")


class _LayerNorm2d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()


class _ResidualCNNBlock(nn.Module):
    def __init__(self, channels, depth):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm = _LayerNorm2d(channels)
        self.scale = 1.0 / depth

    def forward(self, x):
        return x + torch.nn.functional.gelu(self.norm(self.conv(x))) * self.scale


class _BasicResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride=stride, padding=1, bias=False
        )
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_channels)
        self.skip = (
            nn.Identity()
            if stride == 1 and in_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        )

    def forward(self, x):
        return torch.relu(
            self.norm2(self.conv2(torch.relu(self.norm1(self.conv1(x))))) + self.skip(x)
        )


class RankingCNN(nn.Module):
    """One spatial mean-square score per block; overlay is an adaptation."""

    def __init__(
        self,
        arch="cnn3",
        classes=10,
        in_channels=3,
        width_multiplier=1.0,
        residual_blocks=6,
    ):
        super().__init__()
        valid = set(_LAYOUTS) | {"residual_cnn", "resnet18", "resnet56"}
        if arch not in valid or classes < 2:
            raise ValueError("invalid architecture or class count")
        self.classes = classes
        self.arch = arch
        if arch == "residual_cnn":
            if int(residual_blocks) < 1:
                raise ValueError("residual_blocks must be positive")
            channels = max(4, round(32 * width_multiplier))
            self.stem = nn.Conv2d(in_channels, channels, 3, padding=1)
            self.blocks = nn.ModuleList(
                [
                    _ResidualCNNBlock(channels, int(residual_blocks))
                    for _ in range(int(residual_blocks))
                ]
            )
            self.resnet = False
            return
        if arch in {"resnet18", "resnet56"}:
            base = max(4, round(16 * width_multiplier))
            self.stem = nn.Sequential(
                nn.Conv2d(in_channels, base, 3, padding=1, bias=False),
                nn.BatchNorm2d(base),
                nn.ReLU(inplace=False),
            )
            repeats = (2, 2, 2, 2) if arch == "resnet18" else (9, 9, 9)
            stage_widths = (
                (base, base * 2, base * 4, base * 8)
                if arch == "resnet18"
                else (base, base * 2, base * 4)
            )
            blocks = []
            current = base
            for stage, width in enumerate(stage_widths):
                for idx in range(repeats[stage]):
                    stride = 2 if stage > 0 and idx == 0 else 1
                    blocks.append(_BasicResidualBlock(current, width, stride))
                    current = width
            self.blocks = nn.ModuleList(blocks)
            self.resnet = True
            self.stage_layout = list(repeats)
            return
        widths, pools = _LAYOUTS[arch]
        self.resnet = False
        blocks = []
        channels = in_channels
        for i, width in enumerate(widths, 1):
            out = max(1, round(width * width_multiplier))
            seq = [nn.Conv2d(channels, out, 3, padding=1), nn.ReLU()]
            if i in pools:
                seq.append(nn.MaxPool2d(2))
            blocks.append(nn.Sequential(*seq))
            channels = out
        self.blocks = nn.ModuleList(blocks)

    def overlay(self, x, labels):
        flat = x.flatten(1).clone()
        if flat.shape[1] < self.classes:
            raise ValueError("image too small for label overlay")
        flat[:, : self.classes] = torch.nn.functional.one_hot(labels, self.classes).to(
            x.dtype
        )
        return flat.reshape_as(x)

    def scores(self, x, labels, horizon=None):
        return [
            self.goodness(h) for h in self.forward_chain(x, labels, horizon=horizon)
        ]

    def forward_chain(self, x, labels, detach_between=False, horizon=None):
        h = self.overlay(x, labels)
        outputs = []
        depth = len(self.blocks)
        if hasattr(self, "stem"):
            h = self.stem(h)
        if detach_between:
            horizon = 1
        if horizon is not None and (horizon < 1 or depth % horizon):
            raise ValueError("horizon must divide depth")
        for i, block in enumerate(self.blocks):
            # A trainable stem belongs to the first local block; boundaries begin
            # between blocks, never between the input and block zero.
            if horizon is not None and i > 0 and i % horizon == 0:
                h = h.detach()
            h = block(h)
            outputs.append(h)
        return outputs

    def goodness(self, h):
        return h.square().sum(1).mean((1, 2))

    def margins(self, x, y_pos, y_neg, detach_between=False, *, concatenate=True):
        batch_norm_training = self.training and any(
            isinstance(module, nn.modules.batchnorm._BatchNorm)
            for module in self.modules()
        )
        if batch_norm_training or not concatenate:
            pos = self.forward_chain(x, y_pos, detach_between)
            neg = self.forward_chain(x, y_neg, detach_between)
        else:
            combined = self.forward_chain(
                torch.cat((x, x), dim=0),
                torch.cat((y_pos, y_neg), dim=0),
                detach_between,
            )
            pos = [activation[: len(x)] for activation in combined]
            neg = [activation[len(x) :] for activation in combined]
        return [self.goodness(a) - self.goodness(b) for a, b in zip(pos, neg)], pos, neg

    def block_parameters(self, index):
        """Return unique trainable ownership; a trainable stem belongs to block zero."""
        params = list(self.blocks[index].parameters())
        if index == 0 and hasattr(self, "stem"):
            params = [*self.stem.parameters(), *params]
        return params

    def losses(self, x, y, neg, method="ranking_ffa", horizon=1, threshold=2.0):
        if method not in (
            "ranking_ffa",
            "threshold_ffa",
            "aggregate_bp",
            "direct_ffa",
        ):
            raise ValueError("unknown method")
        group = None if method == "aggregate_bp" else horizon
        batch_norm_training = self.training and any(
            isinstance(module, nn.modules.batchnorm._BatchNorm)
            for module in self.modules()
        )
        if batch_norm_training:
            pos = self.scores(x, y, group)
            bad = self.scores(x, neg, group)
        else:
            positive_hidden = self.forward_chain(
                torch.cat((x, x), dim=0),
                torch.cat((y, neg), dim=0),
                horizon=group,
            )
            batch_size = len(x)
            pos = [self.goodness(hidden[:batch_size]) for hidden in positive_hidden]
            bad = [self.goodness(hidden[batch_size:]) for hidden in positive_hidden]
        margins = [a - b for a, b in zip(pos, bad)]
        if method == "aggregate_bp":
            return pair_loss(torch.stack(margins).mean(0))
        if method == "threshold_ffa":
            return sum(threshold_loss(a, b, threshold) for a, b in zip(pos, bad))
        if method == "direct_ffa":
            if group != 1:
                raise ValueError("direct_ffa requires horizon 1 (isolated blocks)")
            return direct_credit_loss(margins)
        return sum(pair_loss(m) for m in margins)

    @torch.no_grad()
    def candidate_scores(self, x, chunk_size=10):
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        result = []
        for start in range(0, self.classes, chunk_size):
            labels = torch.arange(
                start, min(start + chunk_size, self.classes), device=x.device
            )
            xx = (
                x[:, None]
                .expand(-1, len(labels), *x.shape[1:])
                .reshape(-1, *x.shape[1:])
            )
            yy = labels.expand(x.shape[0], -1).reshape(-1)
            hidden = self.overlay(xx, yy)
            if hasattr(self, "stem"):
                hidden = self.stem(hidden)
            score_sum = hidden.new_zeros(hidden.shape[0])
            for block in self.blocks:
                hidden = block(hidden)
                score_sum.add_(self.goodness(hidden))
            score = (score_sum / len(self.blocks)).reshape(len(x), len(labels))
            result.append(score)
        return torch.cat(result, 1)
