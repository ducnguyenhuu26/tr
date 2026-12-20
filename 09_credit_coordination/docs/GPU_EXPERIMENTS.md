# GPU experiment plan — Formulation v1

Every run below tests a hypothesis pre-registered in `FORMULATION.md` §7. Run the
stages **in order**: each stage produces something the next one reads (LR tables)
or a gate that must pass. Commands assume the package root
`09_credit_coordination/`, CIFAR in torchvision layout at `$DATA`, outputs at `$OUT`.

| Stage | Config | Tests | Jobs | Epochs | Rough GPU cost* |
|---|---|---|---|---|---|
| G0 preflight | `gpu_smoke.json` + pytest + verification | plumbing, CUDA resume | 3 | 1 | minutes |
| G1 LR grid (SGD) | `g1_lr_grid.json` | fairness gate | 160 | 10 | ~2–3 GPU-h |
| G1b LR grid (Adam) | `g1b_adam_lr_grid.json` | fairness for G4 | 10 | 10 | <1 GPU-h |
| G2 depth main | `g2_depth_main.json` | **H1, H4, H5** (+H6 exploratory) | 75 | 50 | ~8–12 GPU-h |
| G3 first order | `g3_first_order.json` | **H2** | 18 | 20 | ~2–3 GPU-h |
| G4 geometry | `g4_geometry.json` | **H3** | 60 | 50 | ~6–8 GPU-h |
| G5 grid | `g5_residual_cnn_lr_grid.json` | fairness for G5 | 15 | 15 | ~2 GPU-h |
| G5 external | `g5_residual_cnn_L{4,8,16}.json` | H1/H3 on conv residual | 27 | 100 | ~10–15 GPU-h |
| (appendix) native context | `e8_native_baselines.json` | accuracy context only | 18 | 200 | as before |

\*Order-of-magnitude for one T4/P100-class GPU, width 128 MLP; measure G1 wall time
and rescale before booking G2/G4/G5. Use `--workers 2 --devices cuda:0,cuda:1` on Kaggle.

Priority if compute runs short: G0 → G1 → G2 → G3 → G4 → G5. G2 + G3 alone support
the paper's empirical section; G4 is needed for Thesis 3; G5 is external validity.

---

## G0 — preflight (must pass before anything else)

```bash
python -m pytest -q -rs tests
python -m credit_coordination.verification --device cpu --dtype float64 --out $OUT/verification
python -m pytest -q tests/test_verification.py::test_cuda_indexed_checkpoint_resume_on_actual_gpu tests/test_spectral_v2.py::test_spectral_cuda_preserves_device_and_norm
python -m credit_coordination.experiments run --config configs/gpu_smoke.json --device cuda:0 --data-root $DATA/cifar10 --out $OUT/g0
python scripts/cpu_methodology_check.py --out $OUT/g0_methodology --quick   # CPU-side, sanity only
```
Gate: all pass; CUDA skips must now run and pass.

## G1 / G1b — learning-rate fairness grid

```bash
python -m credit_coordination.experiments run --config configs/g1_lr_grid.json --devices cuda:0,cuda:1 --workers 2 --data-root $DATA/cifar10 --out $OUT/g1 --max-hours 8 --resume
python -m credit_coordination.experiments run --config configs/g1b_adam_lr_grid.json --devices cuda:0,cuda:1 --workers 2 --data-root $DATA/cifar10 --out $OUT/g1b --max-hours 8 --resume
python scripts/select_lr.py --grid-out $OUT/g1 --target configs/g2_depth_main.json --target configs/g3_first_order.json --write
python scripts/select_lr.py --grid-out $OUT/g1 --with-optimizer --target configs/g4_geometry.json --write
python scripts/select_lr.py --grid-out $OUT/g1b --with-optimizer --target configs/g4_geometry.json --write
```
Gate: `select_lr.py` exits 0 (no edge LR). On exit 2, extend `lr_grid` on the edge
side for that method only, rerun those cells, select again. Commit the filled
configs before G2 — that commit is the pre-registration of the LRs.

## G2 — depth study (H1, H4, H5)

```bash
python -m credit_coordination.experiments run --config configs/g2_depth_main.json --devices cuda:0,cuda:1 --workers 2 --data-root $DATA/cifar10 --out $OUT/g2 --max-hours 8 --resume
python -m credit_coordination.reporting --input $OUT/g2 --out $OUT/g2/report --archive
```
Analyses (seed = unit, t-intervals):
- H1: per epoch ∈ {0, 10, 50}, regress `log CUE` on `log L` per seed (ranking FFA); report `γ` mean ± CI.
- H3 vs H4 (**decides the thesis sentence**): same regression for `CUE_direct` → `γ_direct`. `γ < 0` with `γ_direct ≈ 0` means the depth cost is objective mismatch (the CPU pilot's outcome); `γ_direct < 0` means coordination.
- H4: `CUE` vs `CUE_direct`, `mismatch_norm_ratio`, ranking vs threshold, per depth.
- H5: total `ELC` vs `CUE` across `L` at epochs 10 and 50.
- Always: `B/O, Q/O, V/O, X/O` stacked by depth; `layer_cos_min`, `frac_layers_negative_cos`; reference validity `min‖p_j‖/max‖p_j‖`.
- Context: final validation accuracy and `T` for all three methods.

## G3 — first-order predictiveness (H2)

```bash
python -m credit_coordination.experiments run --config configs/g3_first_order.json --devices cuda:0,cuda:1 --workers 2 --data-root $DATA/cifar10 --out $OUT/g3 --max-hours 8 --resume
```
Analyses: from `steps.csv`, ratio of actual task reduction raw-local / matched-norm
oracle at each `alpha_multiplier`; compare to `CUE` and to `CUE² κ_u/κ_g`. Random and
global-scalar directions are the negative/positive controls.

## G4 — geometry vs scalar schedules vs preconditioning (H3)

```bash
python -m credit_coordination.experiments run --config configs/g4_geometry.json --devices cuda:0,cuda:1 --workers 2 --data-root $DATA/cifar10 --out $OUT/g4 --max-hours 8 --resume
```
Analyses: 2 depths × {SGD, Adam} × {uniform, increasing, decreasing} (budget-matched,
unit RMS multipliers). Report CUE, `preconditioned_CUE` (Adam), `V/O`, final `T` and
accuracy. H3 supported if schedule effects on CUE are smaller than the 16 → 64 depth
effect and `V/O < 0` persists under every schedule.

## G5 — external validity on a convolutional residual network

```bash
python -m credit_coordination.experiments run --config configs/g5_residual_cnn_lr_grid.json --devices cuda:0,cuda:1 --workers 2 --data-root $DATA/cifar10 --out $OUT/g5grid --max-hours 8 --resume
python scripts/select_lr.py --grid-out $OUT/g5grid --target configs/g5_residual_cnn_L4.json --target configs/g5_residual_cnn_L8.json --target configs/g5_residual_cnn_L16.json --write
# the grid is run at 8 blocks; select_lr fills method@8 — copy those values to @4 and @16 keys by hand and note it in the commit
for L in 4 8 16; do python -m credit_coordination.experiments run --config configs/g5_residual_cnn_L$L.json --devices cuda:0,cuda:1 --workers 2 --data-root $DATA/cifar10 --out $OUT/g5_L$L --max-hours 8 --resume; done
```

## Final held-out evaluation (once, after all analyses are written)

```bash
python -m credit_coordination.final_evaluation --checkpoint $OUT/g2/runs/RUN_ID/checkpoint.pt --data-root $DATA/cifar10 --out $OUT/final/RUN_ID.json --device cuda:0 --confirm-final
```

## What to bring back

Zip each `$OUT/g*` (the reporting `--archive` does this). The minimal set for writing:
`runs.csv`, every `runs/*/credit.csv`, `layer.csv`, `training.csv`, `steps.csv`,
`config_resolved.json`, and the `report/` folders.
