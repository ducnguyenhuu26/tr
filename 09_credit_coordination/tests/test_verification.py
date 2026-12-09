import math
import pytest
import torch
from credit_coordination.verification import (
    circle_case,
    v2_smoke,
    v3_profiles,
    dense_transport_reference,
)
from credit_coordination.balance import balance_from_gradients
from credit_coordination.diagnostics import effective_rank, goodness_gram
from credit_coordination.models import TheoryResidualMLP
from credit_coordination.diagnostics import aggregate_diagnostics
from credit_coordination.objectives import pair_loss
from credit_coordination.experiments import (
    execute_job,
    run_id,
    uniform_wrong_labels,
    stratified_diagnostic_indices,
    IndexedTensorDataset,
    SubsetWithMetadata,
    calibrate_initial_goodness,
    evaluate_validation,
    make_jobs,
    initialize_cuda_device,
)
from credit_coordination.interventions import (
    matched_norm_directions,
    directional_curvature,
    metric_interventions,
)
from torch.utils.data import DataLoader
from credit_coordination.reporting import report


def test_circle_autograd_depth_4():
    r = circle_case(4)
    assert math.isclose(r["CUE"], r["expected_CUE"], rel_tol=1e-8, abs_tol=1e-10)
    assert math.isclose(r["ELC_per_layer"], 0.6, rel_tol=1e-8, abs_tol=1e-10)
    assert r["max_H_error"] < 1e-10


def test_v2_derivative_and_balance():
    assert v2_smoke()["status"] == "PASS"


def test_v3_profile_checks():
    assert v3_profiles()["status"] == "PASS"


def test_dense_transport_reference_checks_individual_terms():
    result = dense_transport_reference()
    assert result["status"] == "PASS"
    assert max(result["individual_balance_term_abs_errors"].values()) < 1e-10


def test_zero_denominator_and_negative_cue():
    z = (torch.zeros(2, dtype=torch.float64),)
    result = balance_from_gradients([z], [z], [z])
    assert result.CUE is None and not result.valid and result.invalid_reason
    p = (torch.tensor([1.0], dtype=torch.float64),)
    g = (torch.tensor([-1.0], dtype=torch.float64),)
    d = (torch.tensor([0.0], dtype=torch.float64),)
    result = balance_from_gradients([p], [g], [d])
    assert result.CUE == -1


def test_elc_uses_uncentered_sample_gram():
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
    r = effective_rank(x, reference_fp64=True)["effective_rank"]
    k = x @ x.T
    expected = float(torch.trace(k) ** 2 / (k * k).sum())
    assert math.isclose(r, expected, rel_tol=1e-12, abs_tol=1e-12)


def test_goodness_gram_rank_is_invariant_to_small_scale():
    for scale in (1.0, 1e-8):
        p = torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True)
        result = goodness_gram(scale * p, [p])
        assert result["rank"] == 2


def test_goodness_gram_matches_exact_rank_deficient_and_zero_references(monkeypatch):
    p = torch.tensor([0.3, -0.7, 1.1], dtype=torch.float64, requires_grad=True)
    x = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [1.0, 2.0, 0.0]],
        dtype=torch.float64,
    )
    score = (x @ p).square()
    jacobian = torch.stack(
        [torch.autograd.grad(value, p, retain_graph=True)[0] for value in score]
    )
    expected = jacobian @ jacobian.T

    copied_shapes = []
    original_cpu = torch.Tensor.cpu

    def track_cpu(tensor, *args, **kwargs):
        copied_shapes.append(tuple(tensor.shape))
        return original_cpu(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", track_cpu)
    actual = goodness_gram(score, [p], reference_fp64=True, score_chunk_size=1)
    assert torch.allclose(
        torch.tensor(actual["eigenvalues"], dtype=torch.float64),
        torch.linalg.eigvalsh(expected),
        atol=1e-11,
        rtol=1e-11,
    )
    assert actual["rank"] == 2 and actual["full_condition_status"] == "rank_deficient"
    assert all(shape == (3,) for shape in copied_shapes)

    zero_score = (p.sum() * 0).expand(3)
    zero = goodness_gram(zero_score, [p], reference_fp64=True)
    assert zero["rank"] == 0 and zero["eig_max"] == 0.0
    assert zero["full_condition_status"] == "rank_deficient"


def test_goodness_gram_condition_numbers_distinguish_full_and_positive_spectrum():
    p = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    full = goodness_gram(torch.stack((2 * p[0], p[1])), [p], reference_fp64=True)
    assert full["rank"] == 2 and full["full_condition_status"] == "finite"
    assert full["condition_number"] == pytest.approx(4.0)
    assert full["positive_spectrum_condition_number"] == pytest.approx(4.0)

    rank_deficient = goodness_gram(
        torch.stack((2 * p[0], p[1], 0 * p[0])), [p], reference_fp64=True
    )
    assert rank_deficient["rank"] == 2
    assert rank_deficient["full_condition_status"] == "rank_deficient"
    assert math.isinf(rank_deficient["condition_number"])
    assert rank_deficient["positive_spectrum_condition_number"] == pytest.approx(4.0)

    zero = goodness_gram((p.sum() * 0).expand(2), [p], reference_fp64=True)
    assert zero["rank"] == 0 and zero["full_condition_status"] == "rank_deficient"
    assert math.isinf(zero["condition_number"])
    assert zero["positive_spectrum_condition_number"] is None


def test_diagnostics_do_not_change_mode_parameters_or_rng():
    torch.manual_seed(71)
    model = TheoryResidualMLP(2, 6, input_dim=12, classes=3).double().train()
    x = torch.randn(4, 3, 2, 2, dtype=torch.float64)
    y = torch.tensor([0, 1, 2, 0])
    neg = torch.tensor([1, 2, 0, 2])
    before = {k: v.clone() for k, v in model.state_dict().items()}
    rng = torch.get_rng_state().clone()
    mode = model.training
    result = aggregate_diagnostics(model, x, y, neg)
    assert model.training == mode
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
    assert result.balance_error_scaled < 1e-10


def test_training_path_unchanged_by_diagnostics_between_updates():
    def run(with_diagnostics):
        torch.manual_seed(5)
        model = TheoryResidualMLP(2, 5, input_dim=12, classes=3).double()
        opt = torch.optim.SGD(model.blocks.parameters(), lr=0.003)
        x = torch.randn(4, 3, 2, 2, dtype=torch.float64)
        y = torch.tensor([0, 1, 2, 0])
        neg = torch.tensor([1, 2, 0, 2])
        states = []
        for n in range(2):
            m, _, _ = model.margins(x, y, neg, detach_between=True)
            opt.zero_grad(set_to_none=True)
            for block, margin in zip(model.blocks, m):
                grads = torch.autograd.grad(
                    pair_loss(margin), list(block.parameters()), retain_graph=True
                )
                for p, g in zip(block.parameters(), grads):
                    p.grad = g.detach()
            opt.step()
            states.append([p.detach().clone() for p in model.blocks.parameters()])
            if with_diagnostics and n == 0:
                aggregate_diagnostics(model, x, y, neg)
        return states, torch.get_rng_state().clone()

    baseline, rng0 = run(False)
    diagnosed, rng1 = run(True)
    assert all(
        torch.equal(a, b) for aa, bb in zip(baseline, diagnosed) for a, b in zip(aa, bb)
    )
    assert torch.equal(rng0, rng1)


def test_epoch_boundary_interrupt_resume_matches_uninterrupted(tmp_path, monkeypatch):
    cfg = {
        "protocol": "smoke",
        "dataset": "synthetic",
        "methods": ["ranking_ffa"],
        "depths": [2],
        "seeds": [4],
        "epochs": 3,
        "width": 6,
        "batch_size": 16,
        "lr": 0.002,
        "smoke_examples": 100,
        "diagnostic_per_class": 1,
        "goodness_gram_pairs": 0,
    }
    job = {
        "protocol": "smoke",
        "dataset": "synthetic",
        "method": "ranking_ffa",
        "depth": 2,
        "seed": 4,
        "epochs": 3,
        "width": 6,
        "batch_size": 16,
        "base_lr": 0.002,
        "threshold": 2.0,
        "optimizer": "SGD",
        "goodness": "sum squared activation",
        "objective": "mean-layer aggregate ranking",
        "lr_scaling": "fixed",
        "data_split": "synthetic smoke",
    }
    job["run_id"] = run_id(job, "test")
    full = execute_job(job, cfg, None, tmp_path / "full", "cpu")
    stopped = execute_job(
        job, cfg, None, tmp_path / "resumed", "cpu", max_hours=120 / 3600
    )
    assert stopped["status"] == "pending_budget" and stopped["completed_epochs"] == 1
    original_load = torch.load
    load_locations = []

    def checked_load(*args, **kwargs):
        load_locations.append(kwargs.get("map_location"))
        return original_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", checked_load)
    resumed = execute_job(job, cfg, None, tmp_path / "resumed", "cpu", resume=True)
    assert load_locations == ["cpu"]
    assert resumed["status"] == "ok" and resumed["completed_epochs"] == 3
    a = torch.load(
        tmp_path / "full" / "runs" / job["run_id"] / "checkpoint.pt",
        map_location="cpu",
        weights_only=False,
    )
    b = torch.load(
        tmp_path / "resumed" / "runs" / job["run_id"] / "checkpoint.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    assert a["step"] == b["step"]
    import csv, json

    rows = list(
        csv.DictReader(
            (tmp_path / "resumed" / "runs" / job["run_id"] / "training.csv").open()
        )
    )
    assert [int(r["epoch"]) for r in rows] == [0, 1, 2, 3]
    assert all(r["official_test_evaluated"] == "False" for r in rows)
    sample = json.loads(
        (
            tmp_path / "resumed" / "runs" / job["run_id"] / "diagnostic_samples.json"
        ).read_text()
    )
    assert (
        set(sample["positive_labels"]) == set(range(10))
        and len(sample["negative_labels"]) == 10
    )
    calibration = json.loads(
        (
            tmp_path / "resumed" / "runs" / job["run_id"] / "calibration_samples.json"
        ).read_text()
    )
    assert calibration["split"] == "training" and set(
        calibration["sample_ids"]
    ).isdisjoint(sample["sample_ids"])


def test_downstream_local_loss_isolated_from_preceding_blocks():
    torch.manual_seed(12)
    model = TheoryResidualMLP(3, 7, input_dim=12, classes=3).double()
    x = torch.randn(5, 3, 2, 2, dtype=torch.float64)
    y = torch.tensor([0, 1, 2, 0, 1])
    neg = torch.tensor([1, 2, 0, 2, 0])
    margins, _, _ = model.margins(x, y, neg, detach_between=True)
    grads = torch.autograd.grad(
        pair_loss(margins[2]), list(model.blocks.parameters()), allow_unused=True
    )
    n_earlier = sum(len(list(block.parameters())) for block in model.blocks[:2])
    assert all(g is None or torch.count_nonzero(g) == 0 for g in grads[:n_earlier])


def test_norm_placement_and_controlled_goodness_initialization():
    model = TheoryResidualMLP(
        2,
        8,
        input_dim=12,
        classes=3,
        norm_placement="post_linear",
        label_embedding_norm=1.25,
    ).double()
    assert model.norm_placement == "post_linear"
    assert torch.allclose(
        torch.linalg.vector_norm(model.label.weight, dim=1),
        torch.full((3,), 1.25, dtype=torch.float64),
        atol=1e-10,
    )
    pre = TheoryResidualMLP(
        2, 8, input_dim=12, classes=3, norm_placement="pre_linear"
    ).double()
    assert pre.norm_placement == "pre_linear"
    x = torch.randn(6, 3, 2, 2, dtype=torch.float64)
    y = torch.tensor([0, 1, 2, 0, 1, 2])
    stats = calibrate_initial_goodness(model, x, y, 8.0)
    assert abs(stats["mean_goodness_after"] - 8.0) < 1e-5
    assert torch.allclose(
        torch.linalg.vector_norm(model.label.weight, dim=1),
        torch.full((3,), 1.25, dtype=torch.float64),
        atol=1e-10,
    )


def test_uniform_wrong_labels_and_stratified_diagnostic_metadata():
    labels = torch.arange(1000) % 5
    g = torch.Generator().manual_seed(33)
    neg = uniform_wrong_labels(labels, 5, g)
    assert torch.all(neg != labels)
    counts = torch.stack([(neg[labels == 0] == k).sum() for k in range(5)])
    assert int(counts[0]) == 0 and int(counts[1:].min()) > 0
    y = torch.arange(200) % 10
    ds = IndexedTensorDataset(torch.zeros(200, 3, 2, 2), y)
    subset = SubsetWithMetadata(ds, list(range(200)))
    ix, ids = stratified_diagnostic_indices(subset, 2, 9)
    assert len(ix) == 20 and len(ids) == 20 and set(y[ix].tolist()) == set(range(10))


def test_validation_evaluates_all_examples_and_intervention_norms():
    model = TheoryResidualMLP(2, 5, input_dim=12, classes=3).eval()
    x = torch.randn(17, 3, 2, 2)
    y = torch.arange(17) % 3
    ds = IndexedTensorDataset(x, y)
    neg = uniform_wrong_labels(y, 3, torch.Generator().manual_seed(4))
    acc, loss, n = evaluate_validation(model, DataLoader(ds, batch_size=4), neg, "cpu")
    assert n == 17 and math.isfinite(acc) and math.isfinite(loss)
    B = [torch.randn(4, 3) for _ in range(3)]
    g = [torch.randn(4, 3) for _ in range(3)]
    d = [torch.randn(4, 3) for _ in range(3)]
    rows = metric_interventions(B, g, d, depth=3)
    for name in ("uniform", "increasing_bounded", "decreasing_bounded"):
        row = next(r for r in rows if r["treatment"] == name)
        assert row["total_update_budget_preserved"]
        assert math.isclose(
            row["weighted_update_direction_norm"],
            row["baseline_update_direction_norm"],
            rel_tol=1e-10,
            abs_tol=1e-12,
        )


def test_undefined_elc_is_missing_and_matched_norm_curvature_checks():
    rank = effective_rank(torch.zeros(4, 3))
    assert rank["effective_rank"] is None and rank["zero"] and rank["invalid_reason"]
    local = [(torch.tensor([3.0, 4.0]),)]
    task = [(torch.tensor([6.0, 8.0]),)]
    oracle, errors = matched_norm_directions(local, task)
    assert torch.allclose(torch.linalg.vector_norm(oracle[0][0]), torch.tensor(5.0))
    assert errors[0] < 1e-6
    p = torch.nn.Parameter(torch.tensor([2.0], dtype=torch.float64))
    curvature = directional_curvature(
        1.5 * p.square().sum(), [p], [torch.tensor([2.0], dtype=torch.float64)]
    )
    assert math.isclose(curvature, 12.0, rel_tol=1e-12)


def test_matched_norm_zero_task_gradient_falls_back_to_local():
    local = [(torch.tensor([3.0, 4.0]),)]
    task = [(torch.zeros(2),)]
    oracle, errors = matched_norm_directions(local, task)
    assert torch.equal(oracle[0][0], local[0][0]) and errors[0] == 0


def test_matched_step_sensitivity_includes_seeded_random_and_scalar_controls():
    from credit_coordination.interventions import evaluate_matched_steps

    p = torch.nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float64))
    model = torch.nn.Module()
    model.register_parameter("p", p)

    def task():
        return (p.square()).sum()

    local = [(torch.tensor([1.0, -1.0], dtype=torch.float64),)]
    task_grad = [(torch.tensor([2.0, 4.0], dtype=torch.float64),)]
    rows = evaluate_matched_steps(
        model,
        task,
        [[p]],
        local,
        task_grad,
        0.1,
        multipliers=(1.0,),
        compute_curvature=True,
        seed=7,
    )
    by_name = {r["direction"]: r for r in rows}
    assert set(by_name) == {
        "raw_local",
        "matched_norm_oracle",
        "matched_norm_random",
        "global_scalar_task",
    }
    assert by_name["matched_norm_random"]["norm_match_error_max"] < 1e-10
    assert by_name["global_scalar_task"]["norm_match_error_max"] < 1e-10
    assert all(math.isfinite(r["curvature"]) for r in rows)
    assert torch.equal(p.detach(), torch.tensor([1.0, 2.0], dtype=torch.float64))


def test_behavior_config_changes_run_identity():
    cfg = {
        "protocol": "theory_aligned",
        "dataset": "cifar10",
        "methods": ["ranking_ffa"],
        "depths": [4],
        "seeds": [0],
        "epochs": 3,
        "width": 8,
        "batch_size": 4,
        "lr": 0.01,
        "run_matched_norm": False,
    }
    job = make_jobs(cfg)[0]
    changed = {**cfg, "run_matched_norm": True, "intervention_epochs": [1]}
    assert run_id(job, "commit", cfg) != run_id(job, "commit", changed)
    assert run_id(job, "commit", cfg) != run_id(job, "commit", {**cfg, "epochs": 4})


def test_cuda_device_forms_initialize_and_reset_peak_per_run(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "init", lambda: calls.append(("init",)))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_device", lambda i: calls.append(("set", i)))
    monkeypatch.setattr(
        torch.cuda, "reset_peak_memory_stats", lambda i: calls.append(("reset", i))
    )
    assert str(initialize_cuda_device("cuda")) == "cuda:1"
    assert str(initialize_cuda_device("cuda:2")) == "cuda:2"
    assert calls == [
        ("init",),
        ("set", 1),
        ("reset", 1),
        ("init",),
        ("set", 2),
        ("reset", 2),
    ]


def test_smoke_failure_is_propagated(monkeypatch, tmp_path):
    import json, sys
    import credit_coordination.experiments as exp

    cfg = {
        "protocol": "smoke",
        "dataset": "synthetic",
        "methods": ["ranking_ffa"],
        "depths": [0],  # invalid model depth makes the isolated worker fail for real
        "seeds": [0],
        "epochs": 1,
        "width": 4,
        "batch_size": 4,
        "lr": 0.001,
    }
    path = tmp_path / "smoke.json"
    path.write_text(json.dumps(cfg))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "experiments",
            "run",
            "--config",
            str(path),
            "--out",
            str(tmp_path / "out"),
            "--device",
            "cpu",
        ],
    )
    monkeypatch.setattr(
        exp,
        "execute_job",
        lambda job, *args, **kwargs: {
            "run_id": job["run_id"],
            "status": "failed",
            "runtime_sec": 0,
            "error": "fixture",
        },
    )
    try:
        exp.main()
    except SystemExit as e:
        assert "STRICT_SMOKE_FAIL" in str(e)
    else:
        raise AssertionError("smoke failure did not propagate to the process")


def test_cifar_gpu_smoke_failure_is_propagated(monkeypatch, tmp_path):
    import json, sys
    import credit_coordination.experiments as exp

    cfg = {
        "protocol": "theory_aligned",
        "dataset": "cifar10",
        "methods": ["ranking_ffa"],
        "depths": [4],
        "seeds": [0],
        "epochs": 1,
        "width": 4,
        "batch_size": 4,
        "lr": 0.001,
        "strict_smoke": True,
    }
    path = tmp_path / "gpu_smoke.json"
    path.write_text(json.dumps(cfg))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "experiments",
            "run",
            "--config",
            str(path),
            "--out",
            str(tmp_path / "gpu_out"),
            "--device",
            "cpu",
        ],
    )
    monkeypatch.setattr(
        exp,
        "execute_job",
        lambda job, *args, **kwargs: {
            "run_id": job["run_id"],
            "status": "failed",
            "runtime_sec": 0,
            "error": "fixture",
        },
    )
    try:
        exp.main()
    except SystemExit as e:
        assert "STRICT_SMOKE_FAIL" in str(e)
    else:
        raise AssertionError("strict CIFAR GPU smoke failure did not propagate")


def test_numerical_diagnostic_tolerance_blocks_smoke_pass(monkeypatch, tmp_path):
    import types
    import credit_coordination.experiments as exp

    cfg = {
        "protocol": "smoke",
        "dataset": "synthetic",
        "methods": ["ranking_ffa"],
        "depths": [2],
        "seeds": [2],
        "epochs": 1,
        "width": 6,
        "batch_size": 16,
        "lr": 0.001,
        "smoke_examples": 60,
        "diagnostic_per_class": 1,
        "goodness_gram_pairs": 0,
        "diagnostic_balance_tolerance": 1e-10,
    }
    job = {
        "protocol": "smoke",
        "dataset": "synthetic",
        "method": "ranking_ffa",
        "depth": 2,
        "seed": 2,
        "epochs": 1,
        "width": 6,
        "batch_size": 16,
        "base_lr": 0.001,
        "threshold": 2.0,
        "optimizer": "SGD",
        "goodness": "sum squared activation",
        "objective": "mean-layer aggregate ranking",
        "lr_scaling": "fixed",
        "data_split": "synthetic smoke",
    }
    job["run_id"] = run_id(job, "tolerance-test")
    monkeypatch.setattr(
        exp,
        "aggregate_diagnostics",
        lambda *a, **k: types.SimpleNamespace(balance_error_scaled=1e-4),
    )
    result = execute_job(job, cfg, None, tmp_path, "cpu")
    assert (
        result["status"] == "failed"
        and "diagnostic balance tolerance failed" in result["error"]
    )


def test_reporting_bootstraps_seed_units_and_keeps_missing_values(tmp_path):
    import csv, json

    root = tmp_path / "campaign"
    out = tmp_path / "report"
    fixtures = (
        ("a", 1, (0.2, 0.4), 0.5, 0.1, "ok", 1, 1, 0.01),
        ("b", 2, (0.6, 0.8), 0.75, 0.3, "ok", 1, 1, 0.01),
        ("duplicate_seed", 1, (0.2, 0.4), 0.5, 0.1, "ok", 1, 1, 0.01),
        ("incomplete", 3, (0.9, 0.9), 0.99, 0.9, "pending_budget", 0, 1, 0.01),
        ("other_lr", 4, (0.98, 0.98), 0.98, 0.98, "ok", 1, 1, 0.02),
        ("other_budget", 5, (0.88, 0.88), 0.88, 0.88, "ok", 2, 2, 0.01),
    )
    for rid, seed, cues, acc, step, status, done, planned, lr in fixtures:
        rd = root / "runs" / rid
        rd.mkdir(parents=True)
        (rd / "config_resolved.json").write_text(
            json.dumps(
                {
                    "protocol": "theory_aligned",
                    "dataset": "cifar10",
                    "method": "ranking_ffa",
                    "depth": 4,
                    "width": 8,
                    "seed": seed,
                    "epochs": planned,
                    "batch_size": 4,
                    "lr": lr,
                    "base_lr": lr,
                    "threshold": 2,
                    "lr_scaling": "fixed",
                }
            )
        )
        (rd / "status.json").write_text(
            json.dumps({"run_id": rid, "status": status, "completed_epochs": done})
        )
        (rd / "training.csv").write_text(
            "run_id,epoch,val_acc,val_loss\n" + f"{rid},0,0.1,2.0\n{rid},1,{acc},1.0\n"
        )
        (rd / "credit.csv").write_text(
            "run_id,epoch,CUE,ELC\n" + f"{rid},0,{cues[0]},\n{rid},1,{cues[1]},\n"
        )
        (rd / "steps.csv").write_text(
            "run_id,direction,alpha_multiplier,actual_reduction,predicted_reduction,curvature\n"
            + f"{rid},matched_norm_oracle,1,{step},{step},-0.2\n"
        )
        (rd / "interventions.csv").write_text(
            "run_id,treatment,CUE,D,O,B,Q,V,X\n" + f"{rid},uniform,0.8,1,2,3,4,5,6\n"
        )
    result = report(root, out)
    assert result["seed_statistics_rows"] >= 5
    with (out / "seed_statistics.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    cue = next(
        r
        for r in rows
        if r["condition"] == "epoch=1"
        and r["metric"] == "CUE"
        and r["base_lr"] == "0.01"
        and r["epochs"] == "1"
    )
    assert (
        math.isclose(float(cue["mean"]), 0.6, abs_tol=1e-12)
        and cue["n_seeds"] == "2"
        and cue["epochs"] == "1"
    )
    assert any(
        r["metric"] == "CUE"
        and r["epochs"] == "1"
        and r["base_lr"] == "0.02"
        and r["n_seeds"] == "1"
        for r in rows
    )
    assert any(
        r["metric"] == "CUE"
        and r["epochs"] == "2"
        and r["base_lr"] == "0.01"
        and r["n_seeds"] == "1"
        for r in rows
    )
    val = next(
        r
        for r in rows
        if r["condition"] == "final_validation"
        and r["metric"] == "val_acc"
        and r["base_lr"] == "0.01"
        and r["epochs"] == "1"
    )
    assert math.isclose(float(val["mean"]), 0.625, abs_tol=1e-12)
    step = next(
        r
        for r in rows
        if r["condition"] == "matched_norm_oracle@alpha_mult=1"
        and r["metric"] == "actual_reduction"
        and r["base_lr"] == "0.01"
        and r["epochs"] == "1"
    )
    assert math.isclose(float(step["mean"]), 0.2, abs_tol=1e-12)
    assert not any(r["metric"] == "ELC" for r in rows)
    with (out / "credit.csv").open(newline="") as f:
        saved = list(csv.DictReader(f))
    assert all(r["ELC"] == "" for r in saved)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires an actual CUDA runtime; run this test on Kaggle GPU",
)
def test_cuda_indexed_checkpoint_resume_on_actual_gpu(tmp_path):
    cfg = {
        "protocol": "smoke",
        "dataset": "synthetic",
        "methods": ["ranking_ffa"],
        "depths": [2],
        "seeds": [7],
        "epochs": 2,
        "width": 6,
        "batch_size": 16,
        "lr": 0.001,
        "smoke_examples": 60,
        "diagnostic_per_class": 1,
        "goodness_gram_pairs": 0,
    }
    job = {
        "protocol": "smoke",
        "dataset": "synthetic",
        "method": "ranking_ffa",
        "depth": 2,
        "seed": 7,
        "epochs": 2,
        "width": 6,
        "batch_size": 16,
        "base_lr": 0.001,
        "threshold": 2.0,
        "optimizer": "SGD",
        "goodness": "sum squared activation",
        "objective": "mean-layer aggregate ranking",
        "lr_scaling": "fixed",
        "data_split": "synthetic smoke",
    }
    job["run_id"] = run_id(job, "cuda-resume")
    first = execute_job(
        job, cfg, None, tmp_path / "cuda_resume", "cuda:0", max_hours=2 / 60
    )
    assert first["status"] == "pending_budget" and first["completed_epochs"] == 1
    resumed = execute_job(
        job, cfg, None, tmp_path / "cuda_resume", "cuda:0", resume=True
    )
    assert resumed["status"] == "ok" and resumed["completed_epochs"] == 2
