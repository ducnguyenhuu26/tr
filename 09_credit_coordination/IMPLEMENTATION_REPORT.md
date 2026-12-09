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
- Earlier delivery reruns above cover the initial implementation pass. The final audit pass below records the actual verification after the audit corrections and replaces the earlier test totals.

## Remaining blockers and limitations

1. **GPU and real-data verification pending:** run CUDA initialization/resume, numerical tolerance checks, CUDA memory reset, two-GPU worker scheduling, CIFAR-10/100, Tiny ImageNet, and final held-out evaluation in Kaggle. No CUDA/GPU result is claimed locally.
2. **Pinned native FFA resume:** upstream train entry points return curves but expose no epoch-boundary resume hooks or per-epoch model callbacks. Their adapter saves final model/optimizer state; the common runner deliberately refuses `--resume` for these methods rather than silently restarting/overwriting. Do not use `--resume` for `e8_native_baselines`; resume is implemented for theory MLP, objective-matched CNN, SGR, and DeeperForward.
3. **Native baseline coverage:** the audited FFA source offers CNN3/CNN6 only for those registered algorithms. Native BP/FFA/SymBa/Layer Collaboration/LPredSim on ResNet18/56 and Tiny ImageNet are not claimed. DeeperForward's implemented train adapter is CIFAR-10 ResNet/TinyCNN; its real-data GPU run remains pending.
4. **Protocol boundaries:** E4's objective-matched CNN spectral run and E5's grouped ranking CNN are separate from the upstream native spectral and grouped-CE reproductions. E6 finite schedules/witness checks are numerical fixtures, not universal proofs. Complete publication figures and final statistical claims await real-data runs.
5. **Held-out final evaluator:** explicit final test evaluation handles CNN, DeeperForward, and pinned native BP, strict FFA, SymBa, Layer Collaboration, and LPredSim checkpoints. Native loading verifies the pinned source checkout before loading tensor-only checkpoint state. Official held-out results remain pending because no official dataset was opened in this CPU pass.

## Final audit implementation pass — 2026-12-08

- Applied the final audit corrections across spectral updates/diagnostics, actual-BP versus strict-local credit reporting, probe sampling and cadence, streamed MLP/CNN scoring, CIFAR tensor caching and normalization, checkpoint validation/resume, seed-level reporting/paired contrasts, result archives, and the Kaggle pilot/export workflow. The frozen math, baseline configurations, and prior result files were preserved.
- Added final held-out evaluation for all five registered native CIFAR baseline families. The evaluator first verifies the pinned upstream source revision, then reconstructs the model from its source classes and loads tensor-only state with `weights_only=True`; it validates run status, epoch count, source identity, and configuration hash. Native inference uses the original label-overlay goodness rule for FFA/SymBa/Layer Collaboration and the original classifier head for BP/LPredSim.
- Ran a synthetic four-example native BP evaluation fixture through the final evaluator path — PASS, all 4 fixture examples processed (fixture accuracy 0.0); this used no official CIFAR test data. Existing synthetic CNN evaluator/reload regression also passed in the full test suite.
- Formatting: `python -m black credit_coordination scripts tests` — PASS. Compilation: `python -m compileall -q credit_coordination scripts` — PASS.
- CPU regressions: `python -m pytest -q -rs tests` — **49 passed, 2 skipped, 0 failed, 57.87 s**. Skips require CUDA: the spectral device/norm regression and actual CUDA indexed-checkpoint resume. Three non-failing warnings were emitted: two Tk/PIL cleanup warnings from the multiprocessing CPU worker test and one empty-legend warning in a plotting regression.
- Final MLP dispatch smoke: `python -m credit_coordination.experiments run --config configs/smoke.json --device cpu --out %TEMP%\\credit_final_smoke_20261208` — PASS, Ranking FFA, Threshold FFA, and aggregate BP all `ok` (3/3); no official test access.
- Frozen-theory CPU numerical checks: `python -m credit_coordination.verification --device cpu --dtype float64 --out %TEMP%\\credit_final_verification_20261208` — V1 PASS (9 cases; max error `2.8866e-15`); V2 PASS (scaled balance error `2.1273e-16`; directional finite-difference relative error `6.4331e-10`); dense transport PASS (Jacobian-gradient max error `5.2042e-18`; `P Phi` max error `5.5511e-17`; each D/O/B/Q/V/X error <= `6.506e-19`); V3 PASS (2,000 finite profiles; continuous/discrete maximum error `2.032e-6`). These numerical fixtures do not establish universal mathematical claims.
- The native held-out evaluator smoke used four synthetic images with a hand-built BP checkpoint and monkeypatched CIFAR loader. It verified source checkout ordering, checkpoint/hash/status checks, model reconstruction, preprocessing and prediction plumbing only. No official CIFAR or Tiny ImageNet held-out records, GPU hardware, or campaign results were accessed or claimed.
- Notebook syntax and prior integration campaign smoke results remain as recorded above; this pass did not launch training or overwrite previous experiment outputs.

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

For a pinned native adapter checkpoint, pass the verified upstream checkout as well:

```bash
python -m credit_coordination.final_evaluation --checkpoint /kaggle/working/credit_results/runs/RUN_ID/native_checkpoint.pt --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results/native_final_test.json --device cuda:0 --baseline-source-root /kaggle/working/baselines/ffa-theory --confirm-final
```

For DeeperForward, pass `--deeperforward-source-root /kaggle/working/baselines/deeperforward` in place of `--baseline-source-root`.

Package and verify the patch-only archive from the repository root:

```powershell
python 09_credit_coordination/scripts/package_for_kaggle.py --out credit_coordination_kaggle.zip
python 09_credit_coordination/scripts/verify_package.py --zip credit_coordination_kaggle.zip
```

## Final audit follow-up — 2026-12-09

- Completed the final CODEX_FINAL_CODE_AUDIT correction pass on `main`; no theoretical objectives, theorems, or experimental questions were changed.
- CNN diagnostics now differentiate BP task covectors through genuine positive/negative graph ancestors. Grouped horizons dispatch to a dedicated executed-gradient diagnostic, record grouped D/O/CUE and ELC, retain B/Q/V/X as null with an explicit decomposition reason, and persist per-layer rows plus strict-local counterfactual norms. The previous `not_applicable_to_strict_direct_credit` placeholder is removed.
- Spectral collection steps now calculate the full task gradient on the same first batch and pre-update model state, align it with optimizer-owned parameters, and report raw/applied full-partition CUE; non-collection updates still omit SVD signatures. At rho=0, collection does not transform deltas. CPU regression coverage includes strict, BP, grouped, and spectral runner paths.
- Goodness-Gram computation now accumulates exact sample-Gram contributions one parameter at a time using chunked batched VJPs, retaining FP32 by default and an explicit FP64 reference path. This avoids retaining a full parameter-concatenated double Jacobian.
- CNN validation split default is 90/10; paired positive/negative CNN loss passes concatenate when BatchNorm training semantics allow and preserve separate native BatchNorm behavior. MLP diagnostics retain compatibility while using true graph ancestors for activation covectors. Reporting selects the noninteractive Agg backend for headless campaign runs.
- Verification after implementation: `python -m pytest -q -rs tests` — **52 passed, 2 skipped, 0 failed, 45.09 s**. The two skips are CUDA-only checks explicitly marked `PENDING_KAGGLE_VERIFICATION`; this host has CPU-only PyTorch. One plotting fixture emitted a non-failing empty-legend warning.
- `python -m compileall -q 09_credit_coordination/credit_coordination 09_credit_coordination/scripts 09_credit_coordination/tests` — PASS. Black 26.12.0 reformatted the five changed Python implementation/test files; formatting made no behavioral changes. The full suite result above preceded formatting; compileall was rerun after formatting.
- Actual GPU resume, CUDA throughput, and real-data pilot remain pending Kaggle verification. No GPU run, full paper campaign, or official held-out dataset evaluation was launched in this pass.

## Targeted final bugfix — 2026-12-09

- Fixed E4 update-credit collection to compute the full mean-layer task gradient on the same pre-update batch/state for both spectral settings, while preserving model buffers and RNG. The spectral optimizer now validates unique physical block ownership, aligns task gradients and measured deltas by parameter identity, and computes block-vector CUE including weights, biases, normalization and assigned stem parameters. Collection remains gated by the configured schedule; rho=0 leaves the update unchanged.
- Restored public common-dispatch reload/evaluation for MLP and SGR alongside CNN. Checkpoint/status validation now uses the canonical scientific configuration hash, validates saved epoch/config identity before completion reuse or held-out access, and preserves runner metadata through worker status updates. SGR prediction uses its trained final CE head; MLP uses its saved residual model and candidate-goodness rule.
- Moved goodness-Gram accumulation to the score device with bounded score chunks and per-parameter Jacobians, retaining the FP64 reference option and rank-deficient condition reporting. Retained CNN checkpoints now carry the resolved diagnostic probes, split fingerprint, class count, threshold policy/value and can be analyzed at the saved epoch without regenerating probes.
- Reporting now groups by named full scientific configuration, excluding only run/seed/sample/calibrated-threshold and execution-only fields; uses named contrast axes; keeps CNN depth contrasts within the declared CNN family; preserves family identifiers; distinguishes candidate CE, paired loss, raw local and BP/grouped diagnostics; and removes aggregate rows from probe averages. Archive export is serialized to completed-run snapshots, restore rejects traversal, and export failures remain visible without changing successful run status.
- Investigated GitHub Actions run `48119789751` at the previous main commit. “Deploy project website” failed at `Configure Pages` because the repository's Pages site was not enabled (`GET /repos/ducnguyenhuu26/tr/pages` returned 404). Added `enablement: true` to `actions/configure-pages@v5`, enabled the repository Pages site for workflow builds using the authenticated GitHub CLI, and reran the workflow. Run `48203289038` passed all steps (`Configure Pages`, upload and deploy; 16 s).
- Added targeted regressions for direct-concatenation CUE (including the `(1,2)` vs `(2,1)` 0.8 case), mixed physical-block ownership, all four E4 horizon/rho runner cells, zero diagnostic SVD on non-collection steps, common-dispatch MLP/SGR/CNN checkpoint reload/evaluation, wrong identity, archive restore/path traversal, retained-checkpoint probe analysis, exact/rank-deficient/zero Gram parity and reporting identities/contrasts.
- Local verification: `python -m compileall -q credit_coordination scripts tests` — PASS. `python -m pytest -q -rs tests` — **59 passed, 2 skipped, 0 failed, 41.26 s**. Both skips are CUDA-only (`test_spectral_cuda_preserves_device_and_norm` and `test_cuda_indexed_checkpoint_resume_on_actual_gpu`) and remain `PENDING_KAGGLE_VERIFICATION`; no CUDA result is claimed. One pre-existing non-failing empty-legend plotting warning remains.
- Small CPU hot-path comparison used identical fixtures and semantics (one thread; float32 score graph with 16 scores and parameter shapes 256+128; 24 CUE blocks with 128+1 values per block and FP64 scalar reductions). Median goodness-Gram times over seven measured repeats were **0.619 ms** for the prior-style chunked CPU-copy reference and **0.842 ms** for device accumulation; maximum eigenvalue error on the same graph was **0.0**. Median blockwise CUE reduction over 21 repeats was **1.736 ms**, versus **0.723 ms** for the direct-concatenation reference; absolute CUE difference was **6.94e-18**. These CPU timings are not evidence of GPU speedup; Kaggle GPU profiling remains pending.
- No full training campaign or official held-out evaluation was run. Kaggle still needs to verify actual CUDA resume, SVD/device behavior and GPU throughput.

## Final three targeted fixes — 2026-12-09

- **Applied-update CUE:** captured raw deltas immediately after the optimizer step, then build applied deltas only after spectral writeback. Raw/applied directions now reflect the raw optimizer update and the actual stored parameter update, respectively; no optimizer state, non-convolution parameter, or rho=0 behavior was changed.
- **Seed-independent reporting:** replaced exclusion-based identity with an explicit named scientific-field allowlist. It reads effective resolved values first and declared nested config values only for omitted fields. Sweep candidates and run/config IDs, seed, sample/probe IDs and labels, split fingerprints, calibration results, paths, devices and execution metadata are excluded. CNN depth contrasts normalize architecture aliases, physical depth and deterministic realized LR under the retained depth-scaled/base-LR policy. Seed pairing and incomplete-run filtering remain intact.
- **Gram condition numbers:** `positive_spectrum_condition_number` is the retained-positive-spectrum ratio, or null when no positive eigenvalue exists. `condition_number` now describes the full Gram and is infinite when numerically rank deficient. `full_condition_status` remains `finite` or `rank_deficient`; the return schema documents the distinction.
- Added three focused regressions: transformed 2x2 convolution update with direct actual-parameter D/O/CUE and rho=0 equivalence; seed-independent runner-shaped metadata, condition separation, CNN depth pairing with depth-scaled LR, E4 paired difference-in-differences and aggregate/incomplete-run handling; exact Gram spectra `(4,1)`, `(4,1,0)` and `(0,0)`.
- Regression detection check: copied the new tests into a detached worktree at base `3eee416` and ran the three targeted cases. **All 3 failed as expected**: base applied CUE was `1.0` instead of `2/sqrt(5)`; base rank-deficient full condition number was `4.0` instead of infinity; base reporting let per-run config/split metadata fragment its condition rows and failed while writing the mixed-schema seed summary instead of aggregating those seeds.
- Targeted tests after correction — **4 passed** with `python -m pytest -q tests/test_spectral_v2.py::test_applied_cue_uses_final_transformed_convolution_update tests/test_verification.py::test_goodness_gram_condition_numbers_distinguish_full_and_positive_spectrum tests/test_reporting_final_pass.py::test_reporting_named_identity_e4_cells_and_cnn_depth_pairing tests/test_reporting_final_pass.py::test_reporting_uses_condition_identity_union_schema_and_spectral_rows`.
- Full CPU suite — **61 passed, 2 skipped, 0 failed, 50.99 s** using `python -m pytest -q -rs tests`. Skips are CUDA-only spectral device/norm and indexed checkpoint resume tests; both remain `PENDING_KAGGLE_VERIFICATION`. One non-failing empty-legend plotting warning was emitted.
- `python -m compileall -q credit_coordination scripts tests` — PASS. No training campaign or official held-out evaluation was run.

