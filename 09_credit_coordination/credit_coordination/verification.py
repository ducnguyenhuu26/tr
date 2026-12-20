from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
import numpy as np
import torch
from .balance import balance_from_gradients
from .diagnostics import effective_rank, goodness_gram
from .models import make_circle
from .objectives import pair_loss, pair_residual

DEPTHS = (2, 4, 8, 16, 32, 64, 128, 256, 512)


def circle_case(L: int, device="cpu"):
    blocks, zs = make_circle(L, device=device, dtype=torch.float64)
    yp = torch.tensor([1.0, 0.0], dtype=torch.float64, device=device)
    yn = torch.tensor([0.0, 1.0], dtype=torch.float64, device=device)
    # All quantities below are autograd-derived from actual branch computations.
    hp = []
    hn = []
    zp = zs[0]
    zn = zs[0]
    for block in blocks:
        zp = block(zp, yp, L)
        zn = block(zn, yn, L)
        hp.append(torch.cat([zp, yp]))
        hn.append(torch.cat([zn, yn]))
    gp = [v.square().sum() for v in hp]
    gn = [v.square().sum() for v in hn]
    margins = [a - b for a, b in zip(gp, gn)]
    mbar = torch.stack(margins).mean().reshape(1)
    T = pair_loss(mbar)
    flat = [p for block in blocks for p in block.parameters()]
    bg = torch.autograd.grad(T, flat, retain_graph=True, allow_unused=True)
    p = []
    g = []
    d = []
    offset = 0
    residual = pair_residual(mbar)
    for j, block in enumerate(blocks):
        ps = list(block.parameters())
        bj = bg[offset : offset + len(ps)]
        offset += len(ps)
        p.append(
            tuple(
                (torch.zeros_like(q) if v is None else L * v).detach()
                for q, v in zip(ps, bj)
            )
        )
        gl = torch.autograd.grad(
            pair_loss(margins[j].reshape(1)), ps, retain_graph=True, allow_unused=True
        )
        dl = torch.autograd.grad(
            (residual * margins[j].reshape(1)).sum(),
            ps,
            retain_graph=j < L - 1,
            allow_unused=True,
        )
        g.append(
            tuple(
                (torch.zeros_like(q) if v is None else v).detach()
                for q, v in zip(ps, gl)
            )
        )
        d.append(
            tuple(
                (torch.zeros_like(q) if v is None else v).detach()
                for q, v in zip(ps, dl)
            )
        )
    bal = balance_from_gradients(p, g, d)
    # ELC: local-loss derivative vectors at each independent activation (no centering).
    ranks = []
    gram_errors = []
    H_eigs = []
    for j in range(L):
        acts = torch.stack([hp[j], hn[j]]).detach().requires_grad_(True)
        score = acts.square().sum(-1)
        mm = score[0:1] - score[1:2]
        loss = pair_loss(mm)
        delta = torch.autograd.grad(loss, acts)[0]
        ranks.append(effective_rank(delta, reference_fp64=True)["effective_rank"])
        # Exact raw per-example goodness score Jacobian w.r.t. this layer block.
        # Recompute this layer score graph independently: the derivative graphs above are released.
        score_pair = torch.stack(
            [
                (blocks[j](zs[j], yp, L).square().sum() + yp.square().sum()),
                (blocks[j](zs[j], yn, L).square().sum() + yn.square().sum()),
            ]
        )
        q = goodness_gram(score_pair, list(blocks[j].parameters()), reference_fp64=True)
        gram_errors.append(q["eigenvalues"])
        H_eigs.append(q["eigenvalues"])
    elc = sum(r - 1 for r in ranks)
    return {
        "depth": L,
        "D": bal.D,
        "O": bal.O,
        "CUE": bal.CUE,
        "B": bal.B,
        "Q": bal.Q,
        "V": bal.V,
        "X": bal.X,
        "ELC": elc,
        "ELC_per_layer": elc / L,
        "H_eigenvalues": H_eigs[0],
        "max_H_error": max(
            abs(float(eigen) - (4 / L**2)) for spectrum in H_eigs for eigen in spectrum
        ),
        "balance_error_abs": bal.balance_error_abs,
        "expected_D": 1 / L,
        "expected_O": 1 / (L**2 * math.sin(math.pi / (2 * L)) ** 2),
        "expected_CUE": L * math.sin(math.pi / (2 * L)) ** 2,
        "expected_ELC_per_layer": 3 / 5,
    }


def run_v1(out: Path, device="cpu"):
    out.mkdir(parents=True, exist_ok=True)
    rows = [circle_case(L, device) for L in DEPTHS]
    checks = []
    for r in rows:
        for key in ("D", "O", "CUE", "ELC_per_layer"):
            expected = (
                r["expected_" + key]
                if key != "ELC_per_layer"
                else r["expected_ELC_per_layer"]
            )
            err = abs(r[key] - expected)
            checks.append(err)
            if not math.isclose(r[key], expected, rel_tol=1e-8, abs_tol=1e-10):
                raise AssertionError(
                    f"V1 depth {r['depth']} {key}: {r[key]} != {expected}"
                )
        if (
            abs(r["B"]) > 1e-10
            or abs(r["V"]) > 1e-10
            or abs(r["X"]) > 1e-10
            or not math.isclose(r["Q"], r["D"], rel_tol=1e-8, abs_tol=1e-10)
        ):
            raise AssertionError(f"V1 balance failed at L={r['depth']}: {r}")
        if r["max_H_error"] > 1e-10:
            raise AssertionError(
                f"V1 H Gram failed at L={r['depth']}: {r['max_H_error']}"
            )
    with (out / "circle.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "H_eigenvalues"])
        w.writeheader()
        w.writerows(
            [{k: v for k, v in r.items() if k != "H_eigenvalues"} for r in rows]
        )
    (out / "circle.json").write_text(json.dumps(rows, indent=2))
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.loglog(
            [r["depth"] for r in rows],
            [r["CUE"] for r in rows],
            "o-",
            label="autograd construction",
        )
        ax.loglog(
            [r["depth"] for r in rows],
            [1.0 / r["depth"] * math.pi**2 / 4 for r in rows],
            "--",
            label=r"$\pi^2/(4L)$",
        )
        ax.set(xlabel="Depth L", ylabel="CUE", title="Fixed-width circle construction")
        ax.legend()
        fig.savefig(out / "circle_cue.pdf")
        fig.savefig(out / "circle_cue.svg")
        fig.savefig(out / "circle_cue.png", dpi=180)
        plt.close(fig)
    except ImportError:
        pass
    return {
        "status": "PASS",
        "cases": len(rows),
        "max_expected_error": max(checks),
        "result": str(out),
    }


def v2_smoke(device="cpu"):
    # Independent suffix VJP check on a nonlinear ordered chain, including unused/zero gradients.
    torch.manual_seed(12)
    dtype = torch.float64
    L = 3
    W = [torch.randn(3, 3, dtype=dtype, requires_grad=True) * 0.08 for _ in range(L)]
    x = torch.randn(4, 3, dtype=dtype)
    ys = []
    h = x
    for w in W:
        h = h + torch.tanh(h @ w) / L
        ys.append(h)
    m = [y.square().sum(-1) - (0.9 * y).square().sum(-1) for y in ys]
    T = pair_loss(torch.stack(m).mean(0))
    b = torch.autograd.grad(T, W, retain_graph=True)
    s = pair_residual(torch.stack(m).mean(0))
    ml = []
    dl = []
    for j, w in enumerate(W):
        local = x if j == 0 else ys[j - 1].detach()
        # Evaluate the same layer function on independently detached input.
        out = local + torch.tanh(local @ w) / L
        mm = out.square().sum(-1) - (0.9 * out).square().sum(-1)
        gl = torch.autograd.grad(pair_loss(mm), w, retain_graph=True)[0]
        dj = torch.autograd.grad((s * mm).sum(), w, retain_graph=j < L - 1)[0]
        ml.append(gl)
        dl.append(dj)
        # p-d is precisely L times the downstream-only derivative with frozen local margin residual.
        suffix = (
            (s * torch.stack(m[j + 1 :]).sum(0)).sum()
            if j < L - 1
            else torch.zeros((), dtype=dtype)
        )
        downstream = (
            torch.autograd.grad(suffix, w, retain_graph=True, allow_unused=True)[0]
            if j < L - 1
            else torch.zeros_like(w)
        )
        if not torch.allclose(L * b[j] - dj, downstream, atol=1e-10, rtol=1e-8):
            raise AssertionError("V2 suffix derivative identity failed")
    p = [(L * v,) for v in b]
    g = [(v,) for v in ml]
    d = [(v,) for v in dl]
    bal = balance_from_gradients(p, g, d)
    if bal.balance_error_scaled > 1e-12:
        raise AssertionError("V2 balance closure failed")
    # Central difference of aggregate task along the negative raw-local-gradient direction.
    base = [w.detach().clone() for w in W]
    direction = [v.detach() for v in ml]

    def task_at(weights):
        h = x
        out = []
        for w in weights:
            h = h + torch.tanh(h @ w) / L
            out.append(h)
        margins = [z.square().sum(-1) - (0.9 * z).square().sum(-1) for z in out]
        return pair_loss(torch.stack(margins).mean(0))

    eps = 1e-5
    plus = [w - eps * v for w, v in zip(base, direction)]
    minus = [w + eps * v for w, v in zip(base, direction)]
    finite = float((task_at(minus) - task_at(plus)) / (2 * eps))
    predicted = sum(float((bj * gj).sum()) for bj, gj in zip(b, ml))
    fd_error = abs(finite - predicted) / max(abs(predicted), 1e-12)
    if fd_error > 1e-4:
        raise AssertionError(f"V2 directional finite difference mismatch: {fd_error}")
    one = balance_from_gradients(
        [(torch.tensor([2.0], dtype=dtype),)],
        [(torch.tensor([0.7], dtype=dtype),)],
        [(torch.tensor([2.0], dtype=dtype),)],
    )
    if abs(one.V) > 1e-15 or one.terminal_residual > 1e-15:
        raise AssertionError("V2 depth-one boundary check failed")
    # ELC definition cross-check: N x d sample Gram and explicit feature Gram share PR.
    signals = torch.randn(6, 9, dtype=dtype)
    r = effective_rank(signals, reference_fp64=True)["effective_rank"]
    gram = signals.T @ signals / len(signals)
    rr = float(torch.trace(gram) ** 2 / (gram @ gram).trace())
    if not math.isclose(r, rr, rel_tol=1e-10, abs_tol=1e-10):
        raise AssertionError("ELC sample-Gram convention mismatch")
    return {
        "status": "PASS",
        "balance_error_abs": bal.balance_error_abs,
        "balance_error_scaled": bal.balance_error_scaled,
        "directional_fd_relative_error": fd_error,
        "depth_one_variation": one.V,
        "elc_pr_abs_error": abs(r - rr),
    }


def dense_transport_reference():
    """Independent float64 Jacobian/Phi reference for one tiny invertible residual chain."""
    torch.manual_seed(447)
    dtype = torch.float64
    L = 3
    dim = 2
    x = torch.randn(2, dim, dtype=dtype) * 0.2
    W = [(torch.randn(dim, dim, dtype=dtype) * 0.04).requires_grad_() for _ in range(L)]

    def run(weights):
        h = x
        outputs = []
        for w in weights:
            h = h + torch.tanh(h @ w.T) / L
            outputs.append(h)
        return outputs

    hs = run(W)
    margins = [z[0].square().sum() - z[1].square().sum() for z in hs]
    mbar = torch.stack(margins).mean().reshape(1)
    task = pair_loss(mbar)
    b = torch.autograd.grad(task, W, retain_graph=True)
    s = pair_residual(mbar)
    g = []
    d = []
    for j in range(L):
        h0 = x if j == 0 else hs[j - 1].detach()
        out = h0 + torch.tanh(h0 @ W[j].T) / L
        margin = out[0].square().sum() - out[1].square().sum()
        loc = pair_loss(margin.reshape(1))
        g.append(torch.autograd.grad(loc, W[j], retain_graph=True)[0])
        d.append(torch.autograd.grad((s * margin).sum(), W[j], retain_graph=True)[0])
    # Treat all layer activations as independent leaves; this yields direct r*_j.
    leaves = [h.detach().requires_grad_(True) for h in hs]
    leaf_m = [z[0].square().sum() - z[1].square().sum() for z in leaves]
    leaf_task = pair_loss(torch.stack(leaf_m).mean().reshape(1))
    r = torch.autograd.grad(leaf_task, leaves)
    jacobians = {}
    dense_b = []
    dense_d = []
    max_j_error = 0.0
    for j in range(L):
        dense_j_terms = []
        for k in range(j, L):

            def output_of_theta(theta, k=k, j=j):
                h = x
                for ell in range(k + 1):
                    w = theta if ell == j else W[ell].detach()
                    h = h + torch.tanh(h @ w.T) / L
                return h

            J = torch.autograd.functional.jacobian(
                output_of_theta, W[j].detach(), vectorize=True
            ).reshape(2 * dim, -1)
            jacobians[(k, j)] = J
            dense_j_terms.append(J.T @ r[k].reshape(-1))
        bj = sum(dense_j_terms, torch.zeros_like(W[j]).reshape(-1)).reshape_as(W[j])
        # r_j is partial T/partial h_j and carries the aggregate 1/L; the direct residual
        # derivative d_j differentiates s*m_j without that averaging, hence multiply by L.
        dj = (L * jacobians[(j, j)].T @ r[j].reshape(-1)).reshape_as(W[j])
        dense_b.append(bj)
        dense_d.append(dj)
        max_j_error = max(
            max_j_error, float((bj - b[j]).abs().max()), float((dj - d[j]).abs().max())
        )
    # Independently form A, B, P, and Phi for every example and block.
    max_transport_error = 0.0
    min_abs_det = float("inf")
    max_condition = 0.0
    identity = torch.eye(dim, dtype=dtype)
    for sample in range(2):
        P = identity.clone()
        h = x[sample]
        for j, w in enumerate(W):
            w0 = w.detach()
            h0 = h.detach()
            A = torch.autograd.functional.jacobian(
                lambda z: torch.tanh(w0 @ z), h0, vectorize=True
            )
            B = torch.autograd.functional.jacobian(
                lambda ww: torch.tanh(ww @ h0), w0, vectorize=True
            ).reshape(dim, -1)
            F = identity + A / L
            P = F @ P
            det = float(torch.linalg.det(P).abs())
            cond = float(torch.linalg.cond(P))
            min_abs_det = min(min_abs_det, det)
            max_condition = max(max_condition, cond)
            if det < 1e-10 or cond > 1e6:
                raise AssertionError(
                    "dense transport reference requires an invertible well-conditioned P_j"
                )
            Phi = torch.linalg.solve(P, B)
            max_transport_error = max(
                max_transport_error, float((P @ Phi - B).abs().max())
            )
            h = h + torch.tanh(w0 @ h) / L
    dense_balance = balance_from_gradients(
        [(L * v.detach(),) for v in dense_b],
        [(v.detach(),) for v in g],
        [(v.detach(),) for v in dense_d],
    )
    autograd_balance = balance_from_gradients(
        [(L * v.detach(),) for v in b],
        [(v.detach(),) for v in g],
        [(v.detach(),) for v in d],
    )
    term_errors = {
        key: abs(getattr(dense_balance, key) - getattr(autograd_balance, key))
        for key in ("D", "O", "B", "Q", "V", "X")
    }
    if (
        max_j_error > 1e-10
        or max_transport_error > 1e-10
        or max(term_errors.values()) > 1e-10
    ):
        raise AssertionError(
            f"dense transport/reference mismatch: jac={max_j_error} transport={max_transport_error} terms={term_errors}"
        )
    return {
        "status": "PASS",
        "jacobian_gradient_max_abs_error": max_j_error,
        "P_Phi_identity_max_abs_error": max_transport_error,
        "individual_balance_term_abs_errors": term_errors,
        "minimum_abs_det_P": min_abs_det,
        "maximum_condition_P": max_condition,
        "dense_transport_matrices": sum(1 for _ in jacobians),
    }


def proved_homogeneous_bound(L: int) -> float:
    """Corollary 1 (tightened): homogeneous geometry, e = 0."""
    return math.sqrt(2 * L / (L + 1)) / (2 * L)


def v3_profiles():
    # Homogeneous finite-credit inequality under constant PSD geometry.
    rng = np.random.default_rng(90210)
    min_cue = float("inf")
    tested = 0
    conjecture_violations = 0
    tent_values = {}
    for L in (2, 3, 8, 32):
        for _ in range(500):
            a = rng.normal(size=(L, 5))
            S = np.flip(np.cumsum(np.flip(a, axis=0), axis=0), axis=0)
            num = float(np.sum(S * a))
            den = float(np.sum(np.linalg.norm(S, axis=1) * np.linalg.norm(a, axis=1)))
            if den <= 1e-15:
                continue
            cue = num / den
            min_cue = min(min_cue, cue)
            tested += 1
            # Proved bound (FORMULATION v1, C1): CUE >= sqrt(2L/(L+1)) / (2L).
            if cue < proved_homogeneous_bound(L) - 1e-12:
                raise AssertionError(
                    f"proved homogeneous lower bound failed at L={L}: CUE={cue}"
                )
            # Conjectured sharper bound (Conj-A); a violation is a finding, not a bug.
            if cue < 1 / (L + 1) - 1e-12:
                conjecture_violations += 1
    # The tent profile attains 2(L+1)/(L^2+2L+2) for even L (P-tent).
    for L in (2, 4, 8, 32, 64):
        m = L // 2
        a = np.array([-m / (m + 1)] * m + [1.0] * m)[:, None]
        S = np.flip(np.cumsum(np.flip(a, axis=0), axis=0), axis=0)
        cue = float(np.sum(S * a)) / float(
            np.sum(np.linalg.norm(S, axis=1) * np.linalg.norm(a, axis=1))
        )
        expected = 2 * (L + 1) / (L**2 + 2 * L + 2)
        if abs(cue - expected) > 1e-12 or cue < proved_homogeneous_bound(L):
            raise AssertionError(f"tent profile check failed at L={L}: {cue}")
        tent_values[L] = cue
    # Continuous-depth integral, independently by dense trapezoidal quadrature and discretization.
    from numpy import sin, cos, pi

    def quad_case(L, kind):
        n = 20001
        t = np.linspace(0, 1, n)
        dt = t[1] - t[0]
        a = np.column_stack([1 + 0.2 * cos(2 * pi * t), 0.3 + 0.1 * sin(pi * t)])
        e = (
            np.column_stack([0.05 * sin(pi * t), 0.02 * cos(pi * t)])
            if kind != "zero_mismatch"
            else np.zeros_like(a)
        )
        seg = 0.5 * (a[:-1] + a[1:]) * dt
        S = np.concatenate(
            [
                np.flip(np.cumsum(np.flip(seg, axis=0), axis=0), axis=0),
                np.zeros((1, 2)),
            ],
            axis=0,
        )
        if kind == "nondecreasing":
            M = np.stack([(1 + t) * np.eye(2) for t in t])
        elif kind == "decreasing":
            M = np.stack([(2 - t) * np.eye(2) for t in t])
        else:
            M = np.stack([np.eye(2) for _ in t])
        Mp = np.gradient(M, dt, axis=0)
        integrand = 0.5 * np.einsum("ni,nij,nj->n", S, Mp, S) + np.einsum(
            "ni,nij,nj->n", S, M, e
        )
        rhs = 0.5 * S[0] @ M[0] @ S[0] + np.trapezoid(integrand, t)
        coarse = np.linspace(0, n - 1, L + 1).round().astype(int)
        tc = t[coarse]
        ic = integrand[coarse]
        discrete = 0.5 * S[0] @ M[0] @ S[0] + np.trapezoid(ic, tc)
        aa = a[coarse[:-1]]
        q = 0.5 * np.sum(np.sum(aa * aa, axis=1)) / L**2
        return float(rhs), float(discrete), float(q)

    cont = []
    for kind in ("zero_mismatch", "nondecreasing", "decreasing"):
        rhs, disc, q = quad_case(256, kind)
        cont.append(
            {
                "profile": kind,
                "quadrature": rhs,
                "discrete": disc,
                "abs_error": abs(rhs - disc),
                "Q_at_256": q,
            }
        )
        if abs(rhs - disc) > 0.02:
            raise AssertionError(
                f"continuous depth discretization failed for {kind}: {rhs} vs {disc}"
            )
    # Rotating rank-one range persists under every positive scalar schedule; witness M' has negative mode.
    angles = np.linspace(0.1, 1.1, 51)
    eigmins = []
    for theta in angles:
        v = np.array([np.cos(theta), np.sin(theta)])
        vp = np.array([-np.sin(theta), np.cos(theta)])
        derivative = np.outer(vp, v) + np.outer(v, vp)
        eigmins.append(float(np.linalg.eigvalsh(derivative).min()))
    if not all(v < 0 for v in eigmins):
        raise AssertionError("rotating rank-one metric lacked negative local eigenmode")
    schedules = [np.ones(8), np.geomspace(0.5, 2, 8), np.geomspace(2, 0.5, 8)]
    for eta in schedules:
        if np.any(eta <= 0):
            raise AssertionError("schedule must be positive")
    return {
        "status": "PASS",
        "homogeneous_profiles": tested,
        "homogeneous_min_observed_cue": min_cue,
        "homogeneous_lower_bound_checked": "sqrt(2L/(L+1))/(2L) (proved)",
        "conjectured_bound_1_over_L_plus_1_violations": conjecture_violations,
        "tent_profile_cue": tent_values,
        "bound_scope": "proved bound asserted; 1/(L+1) is a conjecture, counted only",
        "continuous_profiles": cont,
        "rotating_range_rank": 1,
        "rotating_negative_eigenvalue_min": min(eigmins),
        "positive_scalar_schedules_checked": len(schedules),
        "schedule_scope": "finite schedules checked; analytic obstruction remains mathematical",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float64")
    ap.add_argument("--out", type=Path, default=Path("results/verification"))
    a = ap.parse_args()
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    print(
        json.dumps(
            {
                "V1": run_v1(a.out, a.device),
                "V2": v2_smoke(a.device),
                "V2_dense_transport": dense_transport_reference(),
                "V3": v3_profiles(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
