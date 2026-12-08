# Implementation report — Credit Coordination

## Current completion state

Implementation work now connects real CIFAR-10, CIFAR-100, Tiny ImageNet, theory-aligned MLP/CNN adapters, SGR, pinned native CIFAR baselines, the DeeperForward trainer, experiment scheduling, checkpoint outputs, reporting, and a Kaggle notebook. The frozen theory and E1–E8 research questions were not changed. The full paper campaign was not launched.

This is not a claim that all experimental evidence is complete. This development machine is CPU-only and has no CIFAR/Tiny ImageNet input. GPU/CUDA resume and performance, native CIFAR campaigns, data-backed final evaluation, and GPU numerical gates remain `PENDING_KAGGLE_VERIFICATION`. Two genuine native-adapter limitations remain below.

## Implemented

- Dataset registry supports no-download torchvision CIFAR-10/100 and Tiny ImageNet `wnids.txt`, class folders, and `val_annotations.txt`. Tiny ImageNet shares one deterministic mapping across train/held-out. Train/validation is stratified from training labels. Probe IDs are fixed, disjoint from training calibration, and negative labels are retained. `scripts/prepare_datasets.py` validates attached files without downloading or fabricating data.
- The common experiment runner dispatches the compatible legacy residual MLP unchanged when no architecture is selected; CNN jobs dispatch to RankingCNN CNN3/6/9/12, fixed-shape residual CNN, CIFAR ResNet18 (8 basic blocks), and ResNet56 (27 basic blocks). CNN score/overlay objectives are explicitly labeled adaptations. Full validation is evaluated each epoch; initial epoch zero is saved; held-out access is a separate command gated by `--confirm-final`.
- CNN spectral interpolation transforms actual convolution-weight optimizer deltas while preserving optimizer state and leaving other parameters unchanged. Grouped horizons detach only at group boundaries; grouped-credit CSV rows explicitly mark strict per-block direct credit as inapplicable. E4, E5, and E7 job axes are included in run identities.
- SGR is connected to the common runner using Yang et al. (ICML 2024) Algorithm 1 and Eq. (5)–(6): per-block CE plus lambda times MSE between normalized neighboring input-gradient covectors, with second-order gradients, isolated block optimizers, SGD momentum, cosine schedule, validation-only selection, CPU checkpoint loading, optimizer/scheduler/RNG resume, and train/validation metrics. Native CE heads and its reconciliation objective are declared incompatible with paired-goodness credit decomposition rather than assigned fake metrics.
- The pinned upstream FFA repository is imported only in an isolated subprocess. Production CIFAR-10 adapters use upstream BP, strict Vanilla FFA, SymBa, Layer Collaboration, and LPredSim training functions. Their in-training loader named `test` is replaced by a deterministic validation loader. Final model/optimizer state, training/validation curves, source commit, configuration, and split provenance are saved. The adapter never constructs the official test dataset. Source acquisition is available via `scripts/prepare_baselines.py`; source is not bundled.
- DeeperForward uses the authors' pinned TinyCNN or ResNet `update`, cosine schedulers, validation pruning, atomic epoch checkpoint, optimizer/scheduler/RNG restoration, and stratified CIFAR-10 train/validation data. Its public source `main.py` evaluates the official test set every epoch, so it is not invoked; the adapter calls its model update/evaluation methods directly with validation only.
- Matched-norm oracle, zero-task-gradient local fallback, seeded random norm-matched direction, global scalar task direction, directional HVP, finite-step reductions, selected-batch goodness Gram, and normalized metric interventions run in MLP/CNN jobs and report actual direction norms.
- A dynamic scheduler supports multiple CPU or distinct CUDA device workers, atomic per-run ownership leases, per-run atomic statuses, deadline-aware checkpoint boundaries for MLP/CNN/SGR/DeeperForward, resume, and strict smoke failure propagation. Complete run identity includes behavior-changing architecture, width, horizon, spectral rho, optimizer, data split, budget, learning rate, method, and seed.
- Reporting aggregates complete runs at seed level, deduplicates repeated runs by seed, keeps missing values missing, and includes architecture-specific resolved configuration, parameter counts, validation trajectories, diagnostics, interventions, and archives.
- The Kaggle notebook supports the new profiles and automatically fetches pinned source trees only for the native-baseline profile. It distributes jobs over visible GPUs and does not launch a campaign unless a profile is selected.

## Provenance

- Frozen theory source: `Zhaoxian-Wu/ffa-theory`, commit `acb343c5b53149ca790b397b68433c18468f000e`.
- DeeperForward source: `tobysunsun/deeperforward`, commit `f6f5e481a5fa97f89a73c9de3049f5239117ca35`.
- SGR: Yang et al., *Towards Interpretable Deep Local Learning with Successive Gradient Reconciliation*, ICML 2024, Algorithm 1 and Eqs. 5–6. The implementation follows the cited normalized per-example gradient matching step. The pinned article source and audited recipe are recorded in `BASELINE_PROVENANCE.md`.
- Neither external repository's audited revision contains a license file. Code is fetched at runtime into a separate directory and is not redistributed in the Kaggle package.

## Verification executed locally

Environment: Python 3.11.9, PyTorch 2.13.0+cpu, torchvision 0.28.0+cpu. `torch.cuda.is_available()` is false; no real image dataset is attached.

- `python -m compileall -q credit_coordination scripts` — PASS.
- Final `python -m pytest -q -rs tests` — **37 passed, 2 skipped, 0 failed, 12.21 s**. Both skips are explicitly GPU-only: CUDA spectral norm/device preservation and CUDA indexed-checkpoint interrupted/resume. They are `PENDING_KAGGLE_VERIFICATION`, not local failures.
- `python -m credit_coordination.verification --device cpu --dtype float64 --out results/final_complete_verification` — V1 PASS (9 cases, max expected error 2.8866e-15); V2 PASS (scaled balance error 2.1273e-16, directional finite-difference relative error 6.4331e-10); independent dense transport PASS (Jacobian-gradient error 5.2042e-18, `P Phi = B` max error 5.5511e-17, each individual D/O/B/Q/V/X term error <= 6.51e-19); V3 PASS (2,000 finite profiles, lower bound `1/(L+1)`, max quadrature/discrete error 2.04e-6). These finite numerical checks are not universal proofs.
- `python -m credit_coordination.experiments run --config configs/smoke.json --device cpu --out results/final_complete_smoke` — PASS, all 3/3 Ranking FFA, Threshold FFA, and aggregate BP runs `ok`; official test access false.
- `python -m credit_coordination.experiments run --config configs/intervention_smoke.json --device cpu --out results/final_complete_intervention_smoke` — PASS, 1/1 run `ok`, with matched, random/scalar sensitivity, curvature, and metric intervention rows.
- `python -m credit_coordination.experiments run --config configs/cnn_arch_smoke.json --device cpu --out results/final_complete_cnn_arch_smoke` — PASS, 7/7 CNN3/6/9/12, fixed-shape residual CNN, ResNet18, and ResNet56 jobs `ok`, each trained one tiny epoch, evaluated validation, and saved checkpoints. This is plumbing verification, not a performance benchmark.
- `python -m pytest -q tests/test_sgr_runner.py` and common dispatch test — PASS; SGR does a real update, validation, checkpoint reload/resume, and does not access held-out data.
- Pinned-source one-update CPU smoke: BP, strict Vanilla FFA, SymBa, Layer Collaboration, and LPredSim each returned `status=ok` and checkpoint state round-trip `ok` on synthetic train/validation only. DeeperForward TinyCNN returned `status=ok`, updated weights, evaluated output, and checkpoint round-trip `ok`. No score is a research result.
- All configured experiment plans were parsed and materialized locally, including E2 CIFAR-10/100 CNN, E4, E5, E7, SGR, and E8 baseline profiles. No real-data campaign ran.
- Final delivery rerun: `python -m compileall -q credit_coordination scripts` PASS; notebook JSON and all code-cell syntax PASS (8 cells); `python -m credit_coordination.verification --device cpu --dtype float64 --out results/final_delivery_verification` PASS (V1 2.8866e-15; V2 scaled balance 2.1273e-16; directional FD 6.4331e-10; dense Jacobian error 5.2042e-18; `P Phi` error 5.5511e-17; individual D/O/B/Q/V/X errors <= 6.506e-19; 2,000 finite V3 profiles); final common CPU smoke PASS (3/3 runs); final intervention smoke PASS (1/1). CNN architecture smoke remains 7/7 from the prior complete rerun. The freshly extracted Kaggle archive independently passed its embedded full test, planning, and float64 verification checks (`FRESH_EXTRACTION_PACKAGE_CHECK_PASS`). No CPU training beyond tiny smoke fixtures was performed.
- Final correction pass, 2026-12-08: `python -m compileall -q credit_coordination scripts tests` PASS; `python -m pytest -q -rs tests` PASS (**45 passed, 2 skipped, 0 failed, 93.05 s**). Skips are CUDA spectral/device preservation and CUDA indexed-checkpoint resume; both require the actual Kaggle GPU and are not reported as local passes.
- Repeated verified numerical command: `python -m credit_coordination.verification --device cpu --dtype float64 --out results/codex_final_corrections_verification` — V1 PASS for 18 matched constant/rotating cases, max expected error `2.8866e-15`; V2 PASS, balance scaled error `2.1273e-16`, directional finite-difference relative error `6.4331e-10`; dense transport PASS, Jacobian error `5.2042e-18`, `P Phi` error `5.5511e-17`, individual D/O/B/Q/V/X errors at most `6.506e-19`; V3 PASS on 2,000 finite profiles with bound `1/(L+1)` and max quadrature/discrete error `2.032e-6`.
- Public command `python -m credit_coordination.experiments run --config configs/smoke.json --device cpu --out results/codex_final_corrections_smoke` — strict PASS, 3/3 Ranking FFA, Threshold FFA, aggregate BP, all completed one epoch and report `official_test_evaluated=false`.
- Pinned-source smoke command loop for `bp`, `vanilla_ffa`, `symba`, `layer_collab`, and `lpredsim` — each actual source implementation returned `status=ok`, trained on four synthetic examples, evaluated on disjoint two-example synthetic validation, and passed checkpoint reload/predictor evaluation. DeeperForward TinyCNN also returned `status=ok`, performed one optimizer step, and passed checkpoint/output-shape round-trip. These are code-path checks, not accuracy comparisons.
- Checkpoint-only E3/E6/E7 command over the three public smoke runs — PASS, analyzed six retained checkpoints across three complete runs without retraining. Reporting command — PASS, produced 60 seed-statistic rows, 27 paired-contrast rows, and PDF/SVG/PNG plots; the smoke fixture has no matched-step or intervention rows.
- Regression additions exercise subprocess sequential/parallel parity and interrupted-resume equivalence, CNN12 horizons 1/2/3/4/6/12 with executed-group gradient reach, E4's four `(horizon, rho)` conditions, actual raw/applied spectral deltas and dtype-aware rounding tolerances, chunked VJP Gram parity, and seed-free config grouping. The final-evaluation dispatcher now includes MLP, objective-matched CNN, SGR, native FFA-family, and DeeperForward checkpoint paths; held-out data was not opened locally.

## Remaining blockers and limitations

1. **GPU and real-data verification pending:** run CUDA initialization/resume, numerical tolerance checks, CUDA memory reset, two-GPU worker scheduling, CIFAR-10/100, Tiny ImageNet, and final held-out evaluation in Kaggle. No CUDA/GPU result is claimed locally.
2. **Pinned native FFA resume:** upstream train entry points return curves but expose no epoch-boundary resume hooks or per-epoch model callbacks. Their adapter saves final model/optimizer state; the common runner deliberately refuses `--resume` for these methods rather than silently restarting/overwriting. Do not use `--resume` for `e8_native_baselines`; resume is implemented for theory MLP, objective-matched CNN, SGR, and DeeperForward.
3. **Native baseline coverage:** the audited FFA source offers CNN3/CNN6 only for those registered algorithms. Native BP/FFA/SymBa/Layer Collaboration/LPredSim on ResNet18/56 and Tiny ImageNet are not claimed. DeeperForward's implemented train adapter is CIFAR-10 ResNet/TinyCNN; its real-data GPU run remains pending.
4. **Protocol boundaries:** E4's objective-matched CNN spectral run and E5's grouped ranking CNN are separate from the upstream native spectral and grouped-CE reproductions. E6 finite schedules/witness checks are numerical fixtures, not universal proofs. Complete publication figures and final statistical claims await real-data runs.
5. **Final evaluation remains intentionally unexecuted:** the explicit post-freeze dispatcher now reconstructs MLP, objective-matched CNN, SGR, native BP/Vanilla FFA/SymBa/Layer Collaboration/LPredSim, and DeeperForward checkpoints with method-specific predictors. It requires `--confirm-final`, completed status, configuration identity, and audited source roots for external methods. Local verification used disjoint synthetic splits; real held-out evaluation must be run once after settings are frozen in Kaggle.

## Kaggle preflight and experiment commands

Enable a Kaggle GPU, attach the CIFAR-10 files in torchvision layout, and set `DATA_ROOT` to their path. These commands do not launch the full paper campaign.

```bash
cd /kaggle/working/credit-coordination/09_credit_coordination
python -m pip install -r requirements-extra.txt
nvidia-smi
python -c "import torch,torchvision; assert torch.cuda.is_available(); print(torch.__version__,torchvision.__version__,torch.cuda.get_device_name(0),torch.cuda.mem_get_info())"
python -m pytest -q -rs tests
python -m credit_coordination.verification --device cpu --dtype float64 --out /kaggle/working/credit_results/verification
python scripts/prepare_datasets.py --dataset cifar10 --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results/cifar10_manifest.json
python -m credit_coordination.experiments run --config configs/smoke.json --device cuda:0 --out /kaggle/working/credit_results/smoke
python -m credit_coordination.experiments run --config configs/gpu_smoke.json --devices cuda:0,cuda:1 --workers 2 --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results/gpu_smoke
python -m pytest -q tests/test_verification.py::test_cuda_indexed_checkpoint_resume_on_actual_gpu tests/test_spectral_v2.py::test_spectral_cuda_preserves_device_and_norm
```

After preflight review, select a study profile:

```bash
python -m credit_coordination.experiments plan --config configs/e2_cifar10_cnn.json --out /kaggle/working/credit_results/e2_cifar10
python -m credit_coordination.experiments run --config configs/e2_cifar10_cnn.json --devices cuda:0,cuda:1 --workers 2 --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results/e2_cifar10 --max-hours 8 --resume
python -m credit_coordination.experiments run --config configs/e2_cifar100_cnn.json --devices cuda:0,cuda:1 --workers 2 --data-root /kaggle/input/cifar100 --out /kaggle/working/credit_results/e2_cifar100 --max-hours 8 --resume
python -m credit_coordination.experiments run --config configs/e4_cnn3_spectral.json --devices cuda:0,cuda:1 --workers 2 --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results/e4 --max-hours 8 --resume
python -m credit_coordination.experiments run --config configs/e5_cnn12_grouped.json --devices cuda:0,cuda:1 --workers 2 --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results/e5 --max-hours 8 --resume
python -m credit_coordination.experiments run --config configs/e7_cnn_oracle.json --devices cuda:0,cuda:1 --workers 2 --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results/e7 --max-hours 8 --resume
```

Native baseline setup/run (fresh only; upstream FFA has no resume hook):

```bash
python scripts/prepare_baselines.py --dest /kaggle/working/baselines --only ffa-theory --only deeperforward
python -m credit_coordination.experiments plan --config configs/e8_native_baselines.json --out /kaggle/working/credit_results/e8_native --baseline-source-root /kaggle/working/baselines/ffa-theory --deeperforward-source-root /kaggle/working/baselines/deeperforward
python -m credit_coordination.experiments run --config configs/e8_native_baselines.json --devices cuda:0,cuda:1 --workers 2 --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results/e8_native --max-hours 8 --baseline-source-root /kaggle/working/baselines/ffa-theory --deeperforward-source-root /kaggle/working/baselines/deeperforward
```

When experiment settings are frozen, final CNN held-out evaluation is explicit:

```bash
python -m credit_coordination.final_evaluation --checkpoint /kaggle/working/credit_results/runs/RUN_ID/checkpoint.pt --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results/final_test.json --device cuda:0 --confirm-final
```

Package and verify the patch-only archive from the repository root:

```powershell
python 09_credit_coordination/scripts/package_for_kaggle.py --out credit_coordination_kaggle.zip
python 09_credit_coordination/scripts/verify_package.py --zip credit_coordination_kaggle.zip
```
