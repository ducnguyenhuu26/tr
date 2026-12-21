from __future__ import annotations
import argparse, csv, json, zipfile, math, hashlib
from pathlib import Path
import numpy as np

_SCIENTIFIC_GROUP_FIELDS = frozenset(
    {
        "protocol",
        "dataset",
        "method",
        "objective",
        "source_commit",
        "source_version",
        "source_revision",
        "upstream_commit",
        "reference_commit",
        "method_provenance",
        "baseline_provenance",
        "architecture",
        "resolved_architecture",
        "architecture_family",
        "model_family",
        "arch",
        "depth",
        "physical_block_count",
        "width",
        "width_multiplier",
        "residual_blocks",
        "input_dim",
        "classes",
        "class_count",
        "norm_placement",
        "normalization",
        "normalization_policy",
        "eps",
        "label_embedding_norm",
        "label_embedding_norm_target",
        "initial_goodness_target",
        "goodness",
        "horizon",
        "spectral_rho",
        "optimizer",
        "optimizer_name",
        "optimizer_settings",
        "optimizer_config",
        "lr",
        "base_lr",
        "learning_rate",
        "lr_scaling",
        "lr_scaling_policy",
        "block_lr_schedule",
        "scheduler",
        "momentum",
        "weight_decay",
        "dampening",
        "nesterov",
        "betas",
        "optimizer_eps",
        "sgr_lambda",
        "threshold",
        "threshold_value",
        "threshold_policy",
        "threshold_calibration_policy",
        "epochs",
        "training_steps",
        "max_steps",
        "steps",
        "budget",
        "batch_size",
        "accumulation_steps",
        "examples",
        "smoke_examples",
        "data_split",
        "split_policy",
        "validation_fraction",
        "train_fraction",
        "dataset_fraction",
        "preprocessing",
        "preprocessing_policy",
        "preprocessing_version",
        "image_size",
        "augmentation",
        "augment",
        "run_matched_norm",
        "directional_curvature",
        "intervention_epochs",
        "spectral_diagnostics",
        "goodness_gram_pairs",
        "diagnostic_per_class",
        "diagnostic_every",
        "validation_every",
        "validation_epochs",
        "diagnostic_epochs",
        "diagnostic_balance_tolerance",
        "candidate_chunk",
        "strict_smoke",
        "threshold_calibration_samples_per_class",
        "calibration_per_class",
        "initialization_policy",
        "initialization_samples",
        "label_embedding_policy",
        "stem_width",
        "layer_widths",
        "block_widths",
    }
)
_NESTED_CONFIG_FIELDS = (
    "resolved_config",
    "experiment_config",
    "config",
    "model_config",
    "training_config",
    "data_config",
    "preprocessing_config",
    "optimizer_config",
    "optimizer_settings",
)
_SCIENTIFIC_LIST_FIELDS = frozenset(
    {
        "intervention_epochs",
        "validation_epochs",
        "diagnostic_epochs",
        "betas",
        "layer_widths",
        "block_widths",
    }
)


def _scientific_identity(meta):
    """Extract only named scientific fields from resolved/nested run metadata."""
    collected = {}

    def keep_value(value, key):
        if isinstance(value, dict):
            result = {}
            for child_key, child_value in value.items():
                if child_key not in _SCIENTIFIC_GROUP_FIELDS:
                    continue
                kept = keep_value(child_value, child_key)
                if kept is not None:
                    result[child_key] = kept
            return result
        if isinstance(value, (list, tuple)):
            return list(value) if key in _SCIENTIFIC_LIST_FIELDS else None
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return None

    def visit(source, *, nested=False):
        if not isinstance(source, dict):
            return
        # Nested values fill omissions; effective top-level resolved fields win.
        for key in _NESTED_CONFIG_FIELDS:
            if key in source:
                visit(source[key], nested=True)
        for key, value in source.items():
            if key not in _SCIENTIFIC_GROUP_FIELDS:
                continue
            value = keep_value(value, key)
            if value is None:
                continue
            collected.setdefault(key, value)
            if not nested:
                collected[key] = value

    visit(meta)
    architecture = str(
        collected.get(
            "architecture",
            collected.get("resolved_architecture", collected.get("arch", "")),
        )
        or ""
    ).lower()
    if "architecture_family" not in collected:
        if architecture in {"cnn3", "cnn6", "cnn9", "cnn12", "ranking_cnn"}:
            family = "ranking_cnn"
        elif architecture in {"residual_cnn", "resnet18", "resnet56"}:
            family = "residual_cnn" if architecture == "residual_cnn" else "resnet"
        else:
            family = architecture
        if family:
            collected["architecture_family"] = family
    if "physical_block_count" not in collected and "depth" in collected:
        collected["physical_block_count"] = collected["depth"]
    return collected


def _contrast_family(identity, axis):
    family = dict(identity)
    family.pop(axis, None)
    if axis == "depth":
        architecture = str(
            identity.get(
                "architecture",
                identity.get("resolved_architecture", identity.get("arch", "")),
            )
        ).lower()
        cnn_family = identity.get("architecture_family") in {
            "cnn",
            "ranking_cnn",
            "residual_cnn",
            "resnet",
        } or architecture in {
            "cnn3",
            "cnn6",
            "cnn9",
            "cnn12",
            "ranking_cnn",
        }
        if cnn_family:
            family.pop("architecture", None)
            family.pop("resolved_architecture", None)
            family.pop("arch", None)
            family.pop("depth", None)
            family.pop("physical_block_count", None)
            if (
                family.get("lr_scaling", family.get("lr_scaling_policy"))
                == "depth_scaled"
            ):
                family.pop("lr", None)
                family.pop("learning_rate", None)
    return family


def read_rows(root, name):
    rows = []
    for p in Path(root).rglob(name):
        if "report" in p.parts:
            continue
        with p.open(newline="", encoding="utf-8") as f:
            rows.extend(
                r for r in csv.DictReader(f) if r.get("row_type") != "seed_mean"
            )
    return rows


def report(input_dir, out_dir):
    src = Path(input_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    training = read_rows(src, "training.csv")
    credit = read_rows(src, "credit.csv")
    layers = read_rows(src, "layer.csv")
    steps = read_rows(src, "steps.csv")
    interventions = read_rows(src, "interventions.csv")
    spectral = read_rows(src, "spectral.csv")
    for name, rows in (
        ("training.csv", training),
        ("credit.csv", credit),
        ("layer.csv", layers),
        ("steps.csv", steps),
        ("interventions.csv", interventions),
        ("spectral.csv", spectral),
        ("rules.csv", read_rows(src, "rules.csv")),
        ("transport.csv", read_rows(src, "transport.csv")),
    ):
        if rows:
            fields = list(dict.fromkeys(key for row in rows for key in row))
            with (out / name).open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                w.writeheader()
                w.writerows(rows)
    statuses = []
    for p in src.rglob("status.json"):
        if "report" in p.parts:
            continue
        try:
            statuses.append(json.loads(p.read_text()))
        except (OSError, json.JSONDecodeError):
            continue
    (out / "run_status.json").write_text(json.dumps(statuses, indent=2))
    # Seed is the replication unit: first average repeated checkpoints in a run.
    run_meta = {}
    for p in src.rglob("config_resolved.json"):
        if "report" in p.parts:
            continue
        try:
            run_meta[p.parent.name] = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
    statuses_by_run = {s.get("run_id"): s for s in statuses if s.get("run_id")}

    def is_complete(rid):
        meta = run_meta.get(rid, {})
        state = statuses_by_run.get(rid, {})
        try:
            return state.get("status") == "ok" and int(
                state.get("completed_epochs", -1)
            ) >= int(meta["epochs"])
        except (KeyError, TypeError, ValueError):
            return False

    def number(v):
        try:
            q = float(v)
            return q if math.isfinite(q) else None
        except (TypeError, ValueError):
            return None

    run_values = {}

    def base_key(meta):
        identity = _scientific_identity(meta)
        encoded = json.dumps(
            identity, sort_keys=True, default=str, separators=(",", ":")
        )
        condition_id = hashlib.sha256(encoded.encode()).hexdigest()[:16]
        return (condition_id, encoded)

    def add_run_values(rows, metrics, condition_fn):
        for rid in {r.get("run_id") for r in rows}:
            if not is_complete(rid):
                continue
            rr = [r for r in rows if r.get("run_id") == rid]
            meta = run_meta.get(rid, {})
            if meta.get("seed") is None:
                continue
            base = base_key(meta)
            for condition, subset in condition_fn(rr):
                subset = [
                    row
                    for row in subset
                    if row.get("row_type") not in {"aggregate", "seed_mean", "summary"}
                    and row.get("aggregate") not in {True, "true", "True", 1, "1"}
                ]
                if not subset:
                    continue
                if rows is credit:
                    dimensions = sorted(
                        {
                            (
                                row.get("gradient_kind") or "unspecified",
                                row.get("objective") or "unspecified",
                            )
                            for row in subset
                        }
                    )
                    if dimensions != [("unspecified", "unspecified")]:
                        for gradient_kind, objective in dimensions:
                            typed = [
                                row
                                for row in subset
                                if (
                                    row.get("gradient_kind") or "unspecified",
                                    row.get("objective") or "unspecified",
                                )
                                == (gradient_kind, objective)
                            ]
                            typed_condition = f"{condition}|gradient={gradient_kind}|objective={objective}"
                            for metric in metrics:
                                vals = [number(row.get(metric)) for row in typed]
                                vals = [value for value in vals if value is not None]
                                if vals:
                                    run_values.setdefault(
                                        (base, typed_condition, metric), {}
                                    )[rid] = (
                                        meta.get("seed"),
                                        float(np.mean(vals)),
                                        len(vals),
                                    )
                        continue
                for metric in metrics:
                    vals = [number(r.get(metric)) for r in subset]
                    vals = [v for v in vals if v is not None]
                    if vals:
                        run_values.setdefault((base, condition, metric), {})[rid] = (
                            meta.get("seed"),
                            float(np.mean(vals)),
                            len(vals),
                        )

    def step_conditions(rows):
        groups = {}
        for row in rows:
            condition = f"{row.get('direction')}@alpha_mult={float(row.get('alpha_multiplier',0)):g}"
            groups.setdefault(condition, []).append(row)
        return list(groups.items())

    def intervention_conditions(rows):
        groups = {}
        for row in rows:
            groups.setdefault(row.get("treatment"), []).append(row)
        return list(groups.items())

    def epoch_conditions(rows):
        groups = {}
        for row in rows:
            groups.setdefault(row.get("epoch"), []).append(row)
        return [(f"epoch={epoch}", group) for epoch, group in groups.items()]

    add_run_values(
        credit,
        (
            "CUE",
            "D",
            "O",
            "B",
            "Q",
            "V",
            "X",
            "ELC",
            "ELC_per_layer",
            "B_over_O",
            "Q_over_O",
            "V_over_O",
            "X_over_O",
            "strict_counterfactual_CUE",
        ),
        epoch_conditions,
    )
    for rid in {r.get("run_id") for r in training}:
        if not is_complete(rid):
            continue
        rr = [r for r in training if r.get("run_id") == rid]
        meta = run_meta.get(rid, {})
        if not rr or meta.get("seed") is None:
            continue
        final = [max(rr, key=lambda r: int(r.get("epoch", -1)))]
        base = base_key(meta)
        for metric in ("val_acc", "candidate_cross_entropy", "validation_pair_loss"):
            value = number(final[0].get(metric))
            if value is not None:
                run_values.setdefault((base, "final_validation", metric), {})[rid] = (
                    meta.get("seed"),
                    value,
                    1,
                )
        # Older schemas only have val_loss; retain it as explicitly ambiguous
        # rather than silently calling it CE or paired loss.
        if not any(
            final[0].get(key) not in (None, "")
            for key in ("candidate_cross_entropy", "validation_pair_loss")
        ):
            value = number(final[0].get("val_loss"))
            if value is not None:
                run_values.setdefault(
                    (base, "final_validation", "val_loss_legacy_unspecified"), {}
                )[rid] = (meta.get("seed"), value, 1)
    add_run_values(
        steps, ("actual_reduction", "predicted_reduction", "curvature"), step_conditions
    )
    add_run_values(
        interventions, ("CUE", "D", "O", "B", "Q", "V", "X"), intervention_conditions
    )
    add_run_values(
        spectral,
        ("raw_CUE", "applied_CUE", "raw_D", "raw_O", "applied_D", "applied_O"),
        epoch_conditions,
    )
    seed_rows = []
    bootstrap_rng = np.random.default_rng(20261208)
    for (base, condition, metric), per_run in sorted(run_values.items(), key=str):
        condition_id, identity_json = base
        identity = json.loads(identity_json)
        # Duplicate completed runs with the same seed are one statistical unit.
        by_seed = {}
        for seed, value, count in per_run.values():
            by_seed.setdefault(seed, []).append((value, count))
        observations = sorted(
            (
                (seed, float(np.mean([v for v, _ in vals])), sum(c for _, c in vals))
                for seed, vals in by_seed.items()
            ),
            key=lambda v: str(v[0]),
        )
        values = np.asarray([v for _, v, _ in observations], dtype=float)
        n = len(values)
        boot = (
            np.asarray(
                [
                    bootstrap_rng.choice(values, size=n, replace=True).mean()
                    for _ in range(2000)
                ]
            )
            if n > 1
            else np.asarray([])
        )
        seed_rows.append(
            {
                "condition_id": condition_id,
                **identity,
                "condition": condition,
                "metric": metric,
                "n_seeds": n,
                "seed_ids": json.dumps([s for s, _, _ in observations]),
                "mean": float(values.mean()) if n else None,
                "std": float(values.std(ddof=1)) if n > 1 else None,
                "bootstrap_95_low": float(np.quantile(boot, 0.025)) if n > 1 else None,
                "bootstrap_95_high": float(np.quantile(boot, 0.975)) if n > 1 else None,
                "observations_before_seed_aggregation": sum(
                    count for _, _, _ in observations
                ),
            }
        )
    if seed_rows:
        with (out / "seed_statistics.csv").open("w", newline="", encoding="utf-8") as f:
            fields = list(dict.fromkeys(key for row in seed_rows for key in row))
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(seed_rows)
    contrast_axes = ("depth", "horizon", "spectral_rho")
    paired = {}
    for (base, condition, metric), per_run in run_values.items():
        condition_id, identity_json = base
        identity = json.loads(identity_json)
        for axis in contrast_axes:
            if axis not in identity:
                continue
            axis_value = identity[axis]
            family_identity = _contrast_family(identity, axis)
            family = json.dumps(family_identity, sort_keys=True, default=str)
            bucket = paired.setdefault((axis, family, condition, metric), {})
            for seed, value, _count in per_run.values():
                bucket.setdefault(axis_value, {}).setdefault(seed, []).append(value)
    contrast_rows = []
    for (axis, _family, condition, metric), levels in paired.items():
        values = sorted(levels, key=str)
        for index, left in enumerate(values):
            for right in values[index + 1 :]:
                common = sorted(set(levels[left]) & set(levels[right]), key=str)
                differences = [
                    float(np.mean(levels[right][seed]) - np.mean(levels[left][seed]))
                    for seed in common
                ]
                contrast_rows.append(
                    {
                        "axis": axis,
                        "family_id": hashlib.sha256(_family.encode()).hexdigest()[:16],
                        "left": left,
                        "right": right,
                        "condition": condition,
                        "metric": metric,
                        "n_pairs": len(common),
                        "paired_seeds": json.dumps(common),
                        "mean_difference": (
                            float(np.mean(differences)) if differences else None
                        ),
                        "missing_pairs": json.dumps(
                            sorted(set(levels[left]) ^ set(levels[right]), key=str)
                        ),
                    }
                )
    if contrast_rows:
        with (out / "paired_contrasts.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            w = csv.DictWriter(f, fieldnames=list(contrast_rows[0]))
            w.writeheader()
            w.writerows(contrast_rows)
    factorial_groups = {}
    for (base, condition, metric), per_run in run_values.items():
        _condition_id, identity_json = base
        identity = json.loads(identity_json)
        if "horizon" not in identity or "spectral_rho" not in identity:
            continue
        family_identity = _contrast_family(identity, "horizon")
        family_identity.pop("spectral_rho", None)
        family = json.dumps(family_identity, sort_keys=True, default=str)
        factor = (identity["horizon"], identity["spectral_rho"])
        cell = factorial_groups.setdefault((family, condition, metric), {})
        for seed, value, _count in per_run.values():
            cell.setdefault(factor, {}).setdefault(seed, []).append(value)
    factorial_rows = []
    for (family, condition, metric), cells in factorial_groups.items():
        horizons = sorted({factor[0] for factor in cells}, key=str)
        rhos = sorted({factor[1] for factor in cells}, key=str)
        for low_horizon_index, low_horizon in enumerate(horizons):
            for high_horizon in horizons[low_horizon_index + 1 :]:
                for low_rho_index, low_rho in enumerate(rhos):
                    for high_rho in rhos[low_rho_index + 1 :]:
                        factors = (
                            (low_horizon, low_rho),
                            (low_horizon, high_rho),
                            (high_horizon, low_rho),
                            (high_horizon, high_rho),
                        )
                        if not all(factor in cells for factor in factors):
                            continue
                        seed_sets = [set(cells[factor]) for factor in factors]
                        common = sorted(set.intersection(*seed_sets), key=str)
                        effects = [
                            float(
                                np.mean(cells[factors[3]][seed])
                                - np.mean(cells[factors[2]][seed])
                                - np.mean(cells[factors[1]][seed])
                                + np.mean(cells[factors[0]][seed])
                            )
                            for seed in common
                        ]
                        all_seeds = set.union(*seed_sets)
                        factorial_rows.append(
                            {
                                "contrast": "horizon_x_spectral_rho",
                                "family_id": hashlib.sha256(
                                    family.encode()
                                ).hexdigest()[:16],
                                "horizon_low": low_horizon,
                                "horizon_high": high_horizon,
                                "rho_low": low_rho,
                                "rho_high": high_rho,
                                "condition": condition,
                                "metric": metric,
                                "n_paired_seeds": len(common),
                                "paired_seeds": json.dumps(common),
                                "mean_difference_in_differences": (
                                    float(np.mean(effects)) if effects else None
                                ),
                                "missing_pairs": json.dumps(
                                    sorted(all_seeds - set(common), key=str)
                                ),
                            }
                        )
    if factorial_rows:
        with (out / "factorial_contrasts.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            w = csv.DictWriter(f, fieldnames=list(factorial_rows[0]))
            w.writeheader()
            w.writerows(factorial_rows)
    plots = []
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        if credit:
            fig, axs = plt.subplots(1, 2, figsize=(10, 4))
            methods = {}
            for r in credit:
                key = (r.get("run_id"), int(r["epoch"]))
                methods.setdefault(key[0], []).append(
                    (
                        int(r["epoch"]),
                        number(r.get("B_over_O")),
                        number(r.get("Q_over_O")),
                        number(r.get("V_over_O")),
                        number(r.get("X_over_O")),
                    )
                )
            for rid, rs in methods.items():
                rs.sort()
                axs[0].plot(
                    [r[0] for r in rs],
                    [np.nan if r[2] is None else r[2] for r in rs],
                    alpha=0.65,
                    label=rid[:8],
                )
                axs[1].plot(
                    [r[0] for r in rs],
                    [np.nan if r[3] is None else r[3] for r in rs],
                    alpha=0.65,
                    label=rid[:8],
                )
            axs[0].set(title="Q/O by epoch", xlabel="Epoch", ylabel="Q/O")
            axs[1].set(title="Signed V/O by epoch", xlabel="Epoch", ylabel="V/O")
            for ax in axs:
                ax.legend(fontsize=6)
            fig.tight_layout()
            for ext in ("pdf", "svg", "png"):
                p = out / f"credit_balance.{ext}"
                fig.savefig(p, dpi=180)
                plots.append(str(p))
            plt.close(fig)
        if training:
            fig, ax = plt.subplots()
            for r in training:
                value = number(r.get("val_acc"))
                if value is not None:
                    ax.plot([int(r["epoch"])], [value], "o", alpha=0.7)
            ax.set(title="Full validation accuracy", xlabel="Epoch", ylabel="Accuracy")
            fig.tight_layout()
            for ext in ("pdf", "svg", "png"):
                p = out / f"validation_loss.{ext}"
                fig.savefig(p, dpi=180)
                plots.append(str(p))
            plt.close(fig)
            final_rows = {}
            for row in training:
                value = number(row.get("val_acc"))
                if value is None:
                    continue
                run_id = row.get("run_id")
                epoch = int(row.get("epoch", -1))
                if run_id not in final_rows or epoch > int(final_rows[run_id]["epoch"]):
                    final_rows[run_id] = row
            fig, axes = plt.subplots(1, 3, figsize=(13, 4))
            for axis, name in zip(axes, ("depth", "horizon", "spectral_rho")):
                groups = {}
                for run_id, row in final_rows.items():
                    meta = run_meta.get(run_id, {})
                    value = meta.get(name)
                    if value is None and name == "depth":
                        value = meta.get("architecture")
                    if value is None:
                        continue
                    groups.setdefault((meta.get("method"), value), {}).setdefault(
                        meta.get("seed"), number(row.get("val_acc"))
                    )
                for method in sorted({key[0] for key in groups}, key=str):
                    levels = sorted(
                        (level for candidate, level in groups if candidate == method),
                        key=str,
                    )
                    means = [
                        float(np.mean(list(groups[(method, level)].values())))
                        for level in levels
                    ]
                    axis.plot(levels, means, marker="o", label=str(method))
                axis.set(
                    title=f"Final validation by {name}", xlabel=name, ylabel="Accuracy"
                )
                axis.legend(fontsize=6)
            fig.tight_layout()
            for ext in ("pdf", "svg", "png"):
                path = out / f"validation_by_condition.{ext}"
                fig.savefig(path, dpi=180)
                plots.append(str(path))
            plt.close(fig)
        if spectral:
            fig, ax = plt.subplots()
            grouped_spectral = {}
            for row in spectral:
                meta = run_meta.get(row.get("run_id"), {})
                key = (meta.get("spectral_rho"), meta.get("horizon"), row.get("run_id"))
                grouped_spectral.setdefault(key, []).append(
                    (int(row.get("epoch", -1)), number(row.get("applied_CUE")))
                )
            for (rho, horizon, run_id), values in grouped_spectral.items():
                values.sort()
                ax.plot(
                    [value[0] for value in values],
                    [np.nan if value[1] is None else value[1] for value in values],
                    marker="o",
                    label=f"rho={rho}, h={horizon}, {str(run_id)[:8]}",
                )
            ax.set(title="Applied full-update CUE", xlabel="Epoch", ylabel="CUE")
            ax.legend(fontsize=6)
            fig.tight_layout()
            for ext in ("pdf", "svg", "png"):
                path = out / f"spectral_update_cue.{ext}"
                fig.savefig(path, dpi=180)
                plots.append(str(path))
            plt.close(fig)
    except ImportError:
        pass
    (out / "summary.md").write_text(
        "# Credit coordination run summary\n\n"
        + f"- Runs with status records: {len(statuses)}\n- Training observations: {len(training)}\n- Credit diagnostic observations: {len(credit)}\n- Layer diagnostic observations: {len(layers)}\n- Matched-step observations: {len(steps)}\n- Metric-intervention observations: {len(interventions)}\n- Seed-level summary groups: {len(seed_rows)}\n- Failed/OOM/pending statuses: {sum(s.get('status')!='ok' for s in statuses)}\n\n`seed_statistics.csv` selects final validation metrics, averages repeated diagnostics/steps within each run and condition, then bootstraps over run-level seed units. It reports seed and raw observation counts separately. Missing diagnostic values remain missing.\n"
    )
    return {
        "runs": len(statuses),
        "training_rows": len(training),
        "credit_rows": len(credit),
        "layer_rows": len(layers),
        "step_rows": len(steps),
        "intervention_rows": len(interventions),
        "seed_statistics_rows": len(seed_rows),
        "plots": plots,
        "out": str(out),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--archive", action="store_true")
    ap.add_argument("--campaign")
    a = ap.parse_args()
    r = report(a.input, a.out)
    if a.archive:
        z = Path(a.out).parent / (
            "credit_results_" + (a.campaign or Path(a.out).parent.name) + ".zip"
        )
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
            src = Path(a.input).resolve()
            report_dir = Path(a.out).resolve()
            archive = z.resolve()
            for p in src.rglob("*"):
                if not p.is_file() or p.resolve() == archive:
                    continue
                try:
                    p.resolve().relative_to(report_dir)
                except ValueError:
                    pass
                else:
                    continue
                f.write(p, p.relative_to(src))
        r["archive"] = str(z)
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
