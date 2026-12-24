"""Measure how far the credit turns across depth, from finished checkpoints (no training).

For blocks j <= k let beta_kj be the gradient of the k-th score, with shared pair weights,
in the parameters of block j. Then p_j is the sum of beta_kj over k >= j and d_j = beta_jj,
up to a common factor. See docs/THEORY_TURNING.md.

Usage: python scripts/measure_turning.py --root CAMPAIGN --data DATA --out turning.csv \
           --stages s1_inv s1_sqrt s1_none
Runs already present in the output are skipped.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from credit_coordination.models import TheoryResidualMLP  # noqa: E402
from credit_coordination.objectives import pair_residual  # noqa: E402


def angle(u, v):
    """Angle in radians, accurate for nearly parallel vectors."""
    nu, nv = u.norm(), v.norm()
    if nu == 0 or nv == 0:
        return 0.0
    u, v = u / nu, v / nv
    return float(2 * torch.atan2((u - v).norm(), (u + v).norm()))


def turning(model, x, y, neg):
    """Per-block alignment and credit angles at one state, in double precision."""
    model, x = model.double().eval(), x.double()
    pos, negs = model.forward_chain(x, y), model.forward_chain(x, neg)
    margins = torch.stack(
        [model.goodness(a) - model.goodness(b) for a, b in zip(pos, negs)]
    )
    q = pair_residual(margins.mean(0))
    weights = [block.weight for block in model.blocks]
    depth = len(weights)
    total = [torch.zeros_like(w) for w in weights]
    direct, last = [None] * depth, [None] * depth
    path, widest, head = [0.0] * depth, [0.0] * depth, []
    for k in range(depth):
        grads = torch.autograd.grad(
            (q * margins[k]).sum(), weights[: k + 1], retain_graph=True
        )
        head.append(grads[0].flatten())
        for j, beta in enumerate(grads):
            if j == k:
                direct[j] = beta
            else:
                path[j] += angle(last[j], beta)
                widest[j] = max(widest[j], angle(direct[j], beta))
            last[j] = beta
            total[j] += beta
    # Update that knows the later states but not the transport between blocks.
    signals = [
        torch.stack([2 * q[:, None] * a, -2 * q[:, None] * b]).detach()
        for a, b in zip(pos, negs)
    ]
    start = model.stem(x.flatten(1))
    states = [torch.stack([start + model.label(y), start + model.label(neg)])]
    states += [torch.stack([a, b]) for a, b in zip(pos, negs)]
    tail, ahead = [None] * depth, torch.zeros_like(signals[0])
    for j in reversed(range(depth)):
        ahead = ahead + signals[j]
        source = states[j].detach()
        norm, block = model.norms[j], model.blocks[j]
        post = model.norm_placement == "post_linear"
        branch = F.gelu(norm(block(source)) if post else block(norm(source)))
        value = (branch * ahead).sum() / model.residual_divisor
        tail[j] = torch.autograd.grad(value, weights[j])[0]

    def utilization(update):
        dots = [float((p * u).sum()) for p, u in zip(total, update)]
        sizes = [float(p.norm() * u.norm()) for p, u in zip(total, update)]
        return sum(dots) / sum(sizes), [d / s for d, s in zip(dots, sizes)]

    cue, cosines = utilization(direct)
    tail_cue, tail_cosines = utilization(tail)
    head = torch.stack(head)
    unit = head / head.norm(dim=1, keepdim=True)
    centre = unit.mean(0)
    suffix = head.flip(0).cumsum(0).flip(0)
    common = (suffix * head).sum() / (suffix.norm(dim=1) * head.norm(dim=1)).sum()
    return {
        "cue": cue,
        "tail_cue": tail_cue,
        "first_cosine": cosines[0],
        "first_tail_cosine": tail_cosines[0],
        "turning_path": path[0],
        "turning_net": angle(head[0], head[-1]),
        "turning_cap": max(angle(centre, u) for u in unit),
        "cue_first_metric": float(common),
        "bound_first_metric": math.cos(min(path[0], math.pi) / 2) ** 2,
        "cosines": cosines,
        "widest": widest,
    }


def load(run, data_root, cache):
    from credit_coordination.datasets_v2 import MLP_DATASETS, mlp_dataset

    state = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=False)
    cfg = state.get("config") or state["resolved_config"]
    extra = cfg.get("experiment_config") or cfg
    name = cfg["dataset"]
    if name not in cache:
        data = mlp_dataset(name, data_root / name, train=True)
        cache[name] = data, {int(s): i for i, s in enumerate(data.sample_ids)}
    data, row = cache[name]
    probe = json.loads((run / "diagnostic_samples.json").read_text(encoding="utf-8"))
    x = torch.stack([data[row[int(s)]][0] for s in probe["sample_ids"]])
    model = TheoryResidualMLP(
        depth=int(cfg["depth"]),
        width=int(cfg["width"]),
        input_dim=x[0].numel(),
        classes=MLP_DATASETS[name],
        norm_placement=extra.get("norm_placement", "post_linear"),
        label_embedding_norm=float(extra.get("label_embedding_norm", 1.0)),
        residual_exponent=float(extra.get("residual_exponent", 1.0)),
    )
    model.load_state_dict(state["model"])
    y = torch.tensor(probe["positive_labels"])
    return model, x, y, torch.tensor(probe["negative_labels"]), cfg


def recorded_cue(run):
    """CUE_direct of the last epoch on probe 0, as logged during training."""
    with (run / "credit.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["probe_id"]) == 0]
    return float(max(rows, key=lambda r: int(r["epoch"]))["CUE_direct"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stages", nargs="+", required=True)
    ap.add_argument("--methods", nargs="+", default=["direct_ffa"])
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    done = []
    if a.out.exists():
        with a.out.open(encoding="utf-8") as f:
            done = list(csv.DictReader(f))
    seen, cache = {r["run_id"] for r in done}, {}
    for stage in a.stages:
        for path in sorted((a.root / stage / "runs").glob("*/checkpoint.pt")):
            run = path.parent
            job = json.loads((run / "config_resolved.json").read_text(encoding="utf-8"))
            if job["method"] not in a.methods or run.name in seen:
                continue
            model, x, y, neg, _ = load(run, a.data, cache)
            device = torch.device(a.device)
            result = turning(model.to(device), x.to(device), y.to(device), neg.to(device))
            result = {k: v for k, v in result.items() if not isinstance(v, list)}
            meta = {k: job[k] for k in ("method", "depth", "seed")}
            row = {"run_id": run.name, "stage": stage, **meta, **result}
            row["recorded_cue"] = recorded_cue(run)
            if abs(row["cue"] - row["recorded_cue"]) > 1e-3:
                # Kept in the table; the reader compares the two columns.
                print(f"WARNING: {run} gives {row['cue']}, logged {row['recorded_cue']}")
            done.append(row)
            a.out.parent.mkdir(parents=True, exist_ok=True)
            with a.out.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, list(row))
                writer.writeheader()
                writer.writerows(done)
            print(stage, *meta.values(), round(row["cue"], 3), flush=True)


if __name__ == "__main__":
    main()
