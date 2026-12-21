# GPU experiment plan — Formulation v1.2

Every run below tests a hypothesis pre-registered in `FORMULATION.md` §7 and §12. Run the
stages **in order**: each stage produces something the next one reads (LR tables)
or a gate that must pass. Commands assume the package root
`09_credit_coordination/`, CIFAR in torchvision layout at `$DATA`, outputs at `$OUT`.

| Stage | Config | Tests | Jobs | Epochs | Epochs × L (total) |
|---|---|---|---|---|---|
| G0 preflight | `gpu_smoke.json` + pytest + verification | plumbing, CUDA resume | 3 | 1 | – |
| G1 LR grid (SGD) | `g1_lr_grid.json` | fairness gate | 160 | 10 | 39 680 |
| G1b LR grid (Adam) | `g1b_adam_lr_grid.json` | fairness for G4 | 10 | 10 | 4 000 |
| G2 depth main | `g2_depth_main.json` | **H1, H3, H4, H5** (+H6) | 100 | 50 | 124 000 |
| G3 first order | `g3_first_order.json` | **H2** | 27 | 20 | 15 120 |
| G4 block rates | `g4_geometry.json`, `g4_adam.json` | **H3** | 20 + 10 | 50 | 60 000 |
| G6 LR grids | `g6_{fashion_mnist,cifar100}_lr_grid.json` | fairness for G6 | 48 each | 10 | 13 440 each |
| G6 other data | `g6_{fashion_mnist,cifar100}.json` | **H7** | 18 each | 50 | 25 200 each |
| G5 LR grids | `g5_residual_cnn_lr_grid_L{4,8,16}.json` | fairness for G5 | 12 each | 15 | – |
| G5 residual CNN | `g5_residual_cnn_L{4,8,16}.json` | **H7** | 6 each | 100 | – |
| (appendix) native context | `e8_native_baselines.json` | accuracy context only | 18 | 200 | – |

GPU hours are deliberately not listed: no T4 wall time has been measured yet. Read `runtime_sec` in
`$OUT/g1/runs.csv` and scale by epochs × L (deep MLP jobs) before booking later stages.

Priority if compute runs short: G0 → G1 → G2 → G3 → G4 → G6 → G5. Minimum for submission: G1–G4 and
at least one row of H7.

**Recommended entry point:** `scripts/campaign.py` (Colab: `notebooks/colab_campaign.ipynb`) runs all
stages below in order, resumes, selects LRs and extends a grid once if its best value is at an edge.
It also measures how many
jobs one GPU should run at once (`bench`) and shares the GPU between them. The per-stage commands remain
valid; add `--device cuda:0 --workers N --share-device` to share one GPU.

Run ids contain the commit. A G1 already started at `77ea17c` must be finished there; copy the finished
folder to `ROOT/g1` and its LRs are reused. If G1 has not started, run it from the current commit. G2 and G4 must share one
commit and one GPU type, because the uniform row of the G4 table is read from G2.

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
python scripts/select_lr.py --grid-out $OUT/g1b --with-optimizer --target configs/g4_adam.json --write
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
- H4: from `rules.csv` at ranking checkpoints, paired per seed: `log(O_rank/O_direct) − log(D_rank/D_direct)`, plus the sign of `X`; threshold rows for context.
- Conflict: `negative_budget_share` and per-block cosines at L = 64.
- Transport: `min sigma_min` and share of blocks with `norm_condition_holds = False` from `transport.csv`.
- H5: total `ELC` vs `CUE` across `L` at epochs 10 and 50.
- Always: `B/O, Q/O, V/O, X/O` stacked by depth; `layer_cos_min`, `frac_layers_negative_cos`; reference validity `min‖p_j‖/max‖p_j‖`.
- Context: final validation accuracy and `T` for all four arms.

## G3 — first-order predictiveness (H2)

```bash
python -m credit_coordination.experiments run --config configs/g3_first_order.json --devices cuda:0,cuda:1 --workers 2 --data-root $DATA/cifar10 --out $OUT/g3 --max-hours 8 --resume
```
Analyses: from `steps.csv`, ratio of actual task reduction raw-local / matched-norm
oracle at each `alpha_multiplier`; compare to `CUE` and to `CUE² κ_u/κ_g`. Random and
global-scalar directions are the negative/positive controls.

## G4 — block learning rates and Adam (H3)

```bash
python -m credit_coordination.experiments run --config configs/g4_geometry.json --devices cuda:0,cuda:1 --workers 2 --data-root $DATA/cifar10 --out $OUT/g4 --max-hours 8 --resume
python -m credit_coordination.experiments run --config configs/g4_adam.json --devices cuda:0,cuda:1 --workers 2 --data-root $DATA/cifar10 --out $OUT/g4_adam --max-hours 8 --resume
```
Analyses: collaborative FF, L = 16 and 64: uniform (from G2), increasing, decreasing (unit-RMS
multipliers), Adam. Report CUE, `preconditioned_CUE` (Adam), `V/O`, accuracy. Rule: §12.5, H3.

## G6 — other data, same network (H7)

`$DATA/<name>` must hold the torchvision layout (`FashionMNIST/raw/…`, `cifar-100-python/…`).

```bash
for D in fashion_mnist cifar100; do
  python -m credit_coordination.experiments run --config configs/g6_${D}_lr_grid.json --devices cuda:0,cuda:1 --workers 2 --data-root $DATA/$D --out $OUT/g6grid_$D --max-hours 8 --resume
  python scripts/select_lr.py --grid-out $OUT/g6grid_$D --target configs/g6_$D.json --write
  python -m credit_coordination.experiments run --config configs/g6_$D.json --devices cuda:0,cuda:1 --workers 2 --data-root $DATA/$D --out $OUT/g6_$D --max-hours 8 --resume
done
```
Check that `select_lr.py` exits 0 and commit the filled config before the main run of each dataset.

## G5 — convolutional residual network (H7)

```bash
for L in 4 8 16; do
  python -m credit_coordination.experiments run --config configs/g5_residual_cnn_lr_grid_L$L.json --devices cuda:0,cuda:1 --workers 2 --data-root $DATA/cifar10 --out $OUT/g5grid_L$L --max-hours 8 --resume
  python scripts/select_lr.py --grid-out $OUT/g5grid_L$L --target configs/g5_residual_cnn_L$L.json --write
  python -m credit_coordination.experiments run --config configs/g5_residual_cnn_L$L.json --devices cuda:0,cuda:1 --workers 2 --data-root $DATA/cifar10 --out $OUT/g5_L$L --max-hours 8 --resume
done
```

## Final held-out evaluation (once, after all analyses are written)

```bash
python -m credit_coordination.final_evaluation --checkpoint $OUT/g2/runs/RUN_ID/checkpoint.pt --data-root $DATA/cifar10 --out $OUT/final/RUN_ID.json --device cuda:0 --confirm-final
```

## What to bring back

Zip each `$OUT/g*` (the reporting `--archive` does this). The minimal set for writing:
`runs.csv`, every `runs/*/credit.csv`, `layer.csv`, `training.csv`, `steps.csv`, `rules.csv`, `transport.csv`,
`config_resolved.json`, and the `report/` folders.
