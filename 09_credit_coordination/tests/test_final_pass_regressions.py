import torch
from types import SimpleNamespace

from credit_coordination.cnn_v2 import RankingCNN
from credit_coordination.diagnostics import aggregate_diagnostics, effective_rank
from credit_coordination.datasets_v2 import DecodedCIFARDataset, cifar_preprocessing
from credit_coordination.experiments import config_hash
from credit_coordination.final_evaluation import evaluate as evaluate_final
from credit_coordination.analysis import analyze_checkpoint
from credit_coordination.experiments import execute_job, make_jobs
from credit_coordination.models import TheoryResidualMLP
from credit_coordination.objectives import pair_loss


def _local_losses(model, x, positive, negative):
    margins, _, _ = model.margins(x, positive, negative, detach_between=True)
    return [pair_loss(margin) for margin in margins]


def test_summed_local_backward_matches_per_layer_gradients_and_sgd_step():
    torch.manual_seed(21)
    reference = TheoryResidualMLP(depth=3, width=5, input_dim=7, classes=3)
    optimized = TheoryResidualMLP(depth=3, width=5, input_dim=7, classes=3)
    optimized.load_state_dict(reference.state_dict())
    x = torch.randn(4, 7)
    positive = torch.tensor([0, 1, 2, 0])
    negative = torch.tensor([1, 2, 0, 2])
    learning_rate = 0.01

    reference_losses = _local_losses(reference, x, positive, negative)
    for block, loss in zip(reference.blocks, reference_losses):
        gradients = torch.autograd.grad(
            loss, tuple(block.parameters()), retain_graph=True
        )
        for parameter, gradient in zip(block.parameters(), gradients):
            parameter.grad = gradient.detach().clone()
    reference_gradients = [
        parameter.grad.detach().clone() for parameter in reference.blocks.parameters()
    ]
    with torch.no_grad():
        for parameter in reference.blocks.parameters():
            parameter.add_(parameter.grad, alpha=-learning_rate)

    optimized_losses = _local_losses(optimized, x, positive, negative)
    sum(optimized_losses).backward()
    optimized_parameters = list(optimized.blocks.parameters())
    optimized_gradients = [
        parameter.grad.detach().clone() for parameter in optimized_parameters
    ]
    with torch.no_grad():
        for parameter in optimized_parameters:
            parameter.add_(parameter.grad, alpha=-learning_rate)

    for expected, actual in zip(reference_gradients, optimized_gradients):
        torch.testing.assert_close(expected, actual)
    for expected, actual in zip(
        reference.blocks.parameters(), optimized.blocks.parameters()
    ):
        torch.testing.assert_close(expected, actual)
    torch.testing.assert_close(
        torch.stack(reference_losses).mean(), torch.stack(optimized_losses).mean()
    )


def test_streamed_candidate_scores_match_full_activation_reference():
    torch.manual_seed(31)
    mlp = TheoryResidualMLP(depth=3, width=6, input_dim=12, classes=4)
    cnn = RankingCNN("cnn3", classes=4, width_multiplier=0.125)
    x_mlp = torch.randn(3, 12)
    x_cnn = torch.randn(3, 3, 16, 16)
    with torch.no_grad():
        expected_mlp = []
        for labels in range(mlp.label.num_embeddings):
            y = torch.full((len(x_mlp),), labels)
            expected_mlp.append(
                torch.stack(mlp.forward_chain(x_mlp, y)).square().sum(-1).mean(0)
            )
        expected_mlp = torch.stack(expected_mlp, dim=1)
        expected_cnn = []
        for labels in range(cnn.classes):
            y = torch.full((len(x_cnn),), labels)
            expected_cnn.append(torch.stack(cnn.scores(x_cnn, y)).mean(0))
        expected_cnn = torch.stack(expected_cnn, dim=1)

        torch.testing.assert_close(
            mlp.candidate_scores(x_mlp, chunk_size=2), expected_mlp
        )
        torch.testing.assert_close(
            cnn.candidate_scores(x_cnn, chunk_size=2), expected_cnn
        )


def test_actual_bp_covectors_use_full_chain_ancestors_and_parameter_partition():
    torch.manual_seed(47)
    model = RankingCNN("cnn3", classes=3, width_multiplier=0.125).eval()
    x = torch.randn(3, 3, 16, 16)
    positive = torch.tensor([0, 1, 2])
    negative = torch.tensor([2, 0, 1])
    margins, positive_activations, negative_activations = model.margins(
        x, positive, negative, concatenate=False
    )
    task = pair_loss(torch.stack(margins).mean(0))
    expected_ranks = []
    for activation_pos, activation_neg in zip(
        positive_activations, negative_activations
    ):
        covector_pos, covector_neg = torch.autograd.grad(
            task, (activation_pos, activation_neg), retain_graph=True
        )
        signals = torch.cat([covector_pos.flatten(1), covector_neg.flatten(1)], dim=0)
        expected_ranks.append(effective_rank(signals)["effective_rank"])

    result = aggregate_diagnostics(
        model, x, positive, negative, gradient_kind="actual_bp", goodness_pairs=0
    )
    assert [row["error_effective_rank"] for row in result.layers] == expected_ranks
    assert len(result.layers) == len(model.blocks)
    assert result.ELC == sum(rank - 1 for rank in expected_ranks)
    assert result.balance_error_scaled < 1e-5
    assert result.layers_metadata["gradient_kind"] == "actual_bp"
    # The direct loss on each later activation has a nonzero contribution from
    # earlier graph ancestors; detached/sliced pseudo-ancestors must not pass.
    early_activation = positive_activations[0]
    later_loss = pair_loss(margins[-1])
    earlier_covector = torch.autograd.grad(
        later_loss, early_activation, retain_graph=True, allow_unused=False
    )[0]
    assert torch.count_nonzero(earlier_covector) > 0


def test_decoded_cifar_matches_frozen_to_tensor_and_normalization_values():
    pixels = torch.tensor([[[[0, 255, 128], [64, 32, 16]]]], dtype=torch.uint8).numpy()
    base = SimpleNamespace(data=pixels, targets=[2], sample_ids=["fixture-0"])
    dataset = DecodedCIFARDataset(base)
    image, label = dataset[0]
    expected_image = torch.tensor(pixels[0]).permute(2, 0, 1).float() / 255
    torch.testing.assert_close(image, expected_image)
    assert label == 2 and dataset.sample_ids == ["fixture-0"]
    mean, std = cifar_preprocessing("cifar10", deeperforward=True)
    assert std == (0.2023, 0.1994, 0.2010)
    normalized = DecodedCIFARDataset(base, mean, std)[0][0]
    expected = (image - torch.tensor(mean)[:, None, None]) / torch.tensor(std)[
        :, None, None
    ]
    torch.testing.assert_close(normalized, expected)


def test_public_cnn_final_evaluator_reloads_identical_logits_on_heldout_fixture(
    tmp_path, monkeypatch
):
    import json

    torch.manual_seed(52)
    config = {
        "dataset": "cifar10",
        "architecture": "cnn3",
        "width_multiplier": 0.0625,
        "residual_blocks": 6,
        "epochs": 1,
        "candidate_chunk": 3,
    }
    model = RankingCNN("cnn3", classes=10, width_multiplier=0.0625).eval()
    pixels = torch.randint(0, 256, (4, 8, 8, 3), dtype=torch.uint8).numpy()
    labels = [0, 1, 2, 3]
    fixture = SimpleNamespace(data=pixels, targets=labels, sample_ids=list(range(4)))
    monkeypatch.setattr(
        "credit_coordination.final_evaluation.torchvision_cifar",
        lambda *args, **kwargs: fixture,
    )
    checkpoint_dir = tmp_path / "run"
    checkpoint_dir.mkdir()
    checkpoint = checkpoint_dir / "checkpoint.pt"
    identity = config_hash(config)
    torch.save(
        {
            "model": model.state_dict(),
            "config": config,
            "config_hash": identity,
            "epoch": 1,
        },
        checkpoint,
    )
    (checkpoint_dir / "status.json").write_text(
        json.dumps({"status": "ok", "completed_epochs": 1, "config_hash": identity})
    )
    result = evaluate_final(
        checkpoint, tmp_path, tmp_path / "final.json", device="cpu", confirm_final=True
    )
    image_batch = DecodedCIFARDataset(fixture).pixels.float() / 255
    with torch.inference_mode():
        expected_logits = model.candidate_scores(image_batch, chunk_size=3)
    expected_accuracy = (
        (expected_logits.argmax(1) == torch.tensor(labels)).float().mean().item()
    )
    assert result["heldout_examples"] == 4
    assert result["official_heldout_evaluated"]
    assert result["accuracy"] == expected_accuracy


def test_checkpoint_analysis_recomputes_after_saved_diagnostics_are_deleted(tmp_path):
    torch.set_num_threads(1)
    config = {
        "protocol": "smoke",
        "dataset": "synthetic",
        "methods": ["ranking_ffa"],
        "depths": [2],
        "seeds": [11],
        "epochs": 1,
        "width": 6,
        "batch_size": 8,
        "lr": 0.001,
        "smoke_examples": 40,
        "diagnostic_per_class": 1,
        "goodness_gram_pairs": 0,
    }
    job = make_jobs(config)[0]
    job["run_id"] = "analysis-regression"
    status = execute_job(job, config, None, tmp_path, "cpu")
    assert status["status"] == "ok"
    run_dir = tmp_path / "runs" / job["run_id"]
    for name in ("credit.csv", "layer.csv"):
        (run_dir / name).unlink(missing_ok=True)
    checkpoint = run_dir / "checkpoint.pt"
    before = torch.load(checkpoint, map_location="cpu", weights_only=False)
    result = analyze_checkpoint(checkpoint, tmp_path / "recomputed.json", device="cpu")
    after = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert result["status"] == "ok" and result["e3"]["CUE"] is not None
    assert all(
        torch.equal(before["model"][key], after["model"][key])
        for key in before["model"]
    )


def test_cnn_architecture_depth_is_physical_block_count():
    config = {
        "protocol": "smoke",
        "dataset": "synthetic",
        "methods": ["ranking_ffa"],
        "architectures": ["resnet18", "resnet56"],
        "depths": [3],
        "seeds": [1],
        "epochs": 1,
        "width": 8,
        "batch_size": 4,
        "lr": 0.001,
    }
    jobs = make_jobs(config)
    assert [job["depth"] for job in jobs] == [8, 27]
