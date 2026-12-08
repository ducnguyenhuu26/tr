# Implementation report — Credit Coordination

## Status

The mandatory pre-experiment correction pass is implemented in this package. The frozen research questions, objectives, and mathematical framework were not redesigned. The 75-run paper campaign was not launched. CPU verification and synthetic pipeline checks pass; CIFAR/CUDA execution remains a Kaggle preflight task.

This package is a patch-only theory-aligned residual-MLP adaptation. The upstream repository has no license file, so no upstream implementation is copied into this package. The native CNN/ResNet comparisons and the spectral/locality studies remain separate blockers to a full upstream reproduction.

## Implemented corrections and experimental components

- Validation diagnostics use a fixed, class-stratified validation batch with all ten classes represented. `diagnostic_samples.json` saves sample IDs, positive labels, and uniformly sampled incorrect labels. Candidate accuracy is evaluated across the complete validation split every epoch. Epoch zero is persisted before training.
- Strict local gradient isolation detaches the same source in both residual skip and residual branch. A regression test checks downstream local losses have no gradients in preceding blocks.
- The primary residual branch is `GELU(LayerNorm(Wx))`. The alternative `GELU(W LayerNorm(x))` is explicitly named `pre_linear` in configuration and resolved run metadata.
- Label embeddings start with a controlled row norm and remain fixed at that norm during initialization calibration. The data stem is calibrated to the declared initial mean goodness. Threshold FFA calibrates its goodness threshold at epoch zero. `configs/lr_sensitivity.json` declares fixed versus depth-scaled learning rates at depths 4 and 32.
- Incorrect labels are sampled uniformly from the other classes. Validation negative labels are fixed per run and separate from training draws.
- CUDA RNG state is stored/restored with device-count checks; per-epoch CSV writes use temp-file replacement and are deduplicated by run/epoch; checkpoints contain model, optimizer, step, epoch, RNG states, and resolved-config hash. The reporting archive includes checkpoint files.
- Smoke failures, OOMs, and pending runs produce a nonzero process exit. Smoke, pilot, and tuning do not load/evaluate the official test set.
- The independent dense reference constructs per-sample Jacobians and `P`, `B`, and `Phi`, verifies `P Phi = B`, compares autograd gradients, and checks each `D/O/B/Q/V/X` balance term. V3 checks the homogeneous lower bound `1/(L+1)` on its finite profile set.
- Zero/nonfinite ELC is marked undefined with a reason. Missing diagnostic metrics remain null/NaN in stored and reported outputs rather than being replaced with zero.
- Added matched-norm oracle steps, directional HVP curvature, selected-batch exact goodness-score Jacobian Grams, bounded mean-normalized metric interventions, and seed-clustered bootstrap summaries. `configs/interventions.json` and `configs/lr_sensitivity.json` expose the controls.

## Verification results

Environment: Python 3.11.9, PyTorch 2.13.0+cpu, torchvision 0.28.0+cpu. CUDA is unavailable locally; no CIFAR-10 directory was attached.

- `python -m pytest -q` — **16 passed, 0 failed** (latest run, 9.38 s). Covers the model isolation regression; post-linear/pre-linear architecture naming; embedding norm and initial goodness calibration; incorrect-label sampling; full validation coverage; fixed diagnostic class coverage and persisted sample IDs/negative labels; epoch-zero metrics; resume equivalence and CSV deduplication; strict smoke failure propagation; undefined ELC; matched-norm direction norms and directional curvature; metric schedule normalization; seed-level reporting (including null preservation); V1–V3; and diagnostic state/RNG preservation.
- `python -m credit_coordination.verification --device cpu --dtype float64 --out results/verification_final` — V1 **PASS**, 9 cases, maximum formula error `2.8866e-15`; V2 **PASS**, scaled balance error `2.1273e-16`, finite-difference relative error `6.4331e-10`; dense transport reference **PASS**, gradient error `5.2042e-18`, `P Phi = B` maximum error `5.5511e-17`, and every individual balance term error below `6.51e-19`; V3 **PASS**, 2,000 finite profiles and lower-bound check `1/(L+1)`. Smooth-profile quadrature maximum absolute error was `2.04e-6`. The finite checks are not universal proofs.
- `python -m credit_coordination.experiments run --config configs/smoke.json --device cpu --out results/smoke_p0_final` — **3/3 runs status=ok** (Ranking FFA, Threshold FFA, aggregate BP), epoch 0 plus epoch 1 recorded, full validation evaluated, and official test evaluation false.
- `python -m credit_coordination.experiments run --config configs/intervention_smoke.json --device cpu --out results/intervention_smoke_final` — **1/1 run status=ok**. The matched-norm/HVP and weighted-metric paths completed at epoch zero and epoch one; result rows and checkpoints were written.
- The interrupted-versus-uninterrupted CPU run test produced identical model parameters and step count after resume. Its CSV has exactly epochs 0–3 once each.
- GPU/CIFAR smoke, learning-rate sensitivity execution, pilot, and the 75-run campaign were **not run** because this host has no CUDA device and no CIFAR-10 data. No research results are inferred from synthetic smoke metrics.

Verification artifacts and synthetic smoke outputs are under `results/`. Run outputs are test fixtures, not CIFAR findings.

## Remaining blockers and limitations

1. Run the Kaggle GPU preflight below with an attached CIFAR-10 input. Check the GPU smoke statuses and memory/runtime before starting the pilot.
2. The `lr_sensitivity.json` profile is implemented but still needs execution on GPU/CIFAR before selecting a depth scaling for the paper campaign.
3. Native upstream CNN/ResNet adapters, spectral intervention, grouped locality/CNN12, and external-validity experiments are not implemented in this package. The current residual MLP does not claim to reproduce those upstream models.
4. The selected-batch goodness Gram is exact but quadratic in the selected score count; keep diagnostic pair counts small.
5. V3 finite-profile/quadrature checks validate the implementation and examples only. They do not prove the general mathematical claims.
6. CUDA RNG resume checks are implemented but could not be exercised on this CPU-only host.

## Kaggle GPU preflight commands

Enable a Kaggle GPU, attach CIFAR-10 in torchvision format, and set `DATA_ROOT` to its directory. After cloning the package to `/kaggle/working/credit-coordination`, run these commands from its package directory. They perform verification and the short GPU/CIFAR preflight only; they do not launch the paper campaign.

```bash
cd /kaggle/working/credit-coordination/09_credit_coordination
python -m pip install -r requirements-extra.txt
nvidia-smi
python -c "import torch, torchvision; assert torch.cuda.is_available(), 'Enable a Kaggle GPU'; print(torch.__version__, torchvision.__version__, torch.cuda.get_device_name(0), torch.cuda.mem_get_info())"
python -m pytest -q tests
python -m credit_coordination.verification --device cpu --dtype float64 --out /kaggle/working/credit_results/verification
python -m credit_coordination.experiments run --config configs/smoke.json --device cuda --out /kaggle/working/credit_results/smoke
python -m credit_coordination.experiments plan --config configs/gpu_smoke.json --out /kaggle/working/credit_results/gpu_smoke
python -m credit_coordination.experiments run --config configs/gpu_smoke.json --device cuda --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results/gpu_smoke
python -m credit_coordination.experiments plan --config configs/lr_sensitivity.json --out /kaggle/working/credit_results/lr_sensitivity
python -m credit_coordination.experiments run --config configs/lr_sensitivity.json --device cuda --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results/lr_sensitivity --max-hours 8 --resume
```

Review `status_manifest.json`, per-run `status.json`, `config_resolved.json`, validation counts, and peak CUDA memory after each preflight. Do not start the 75-run core until the smoke and LR-sensitivity outputs are reviewed. To start the pilot later, first plan it and inspect `plan.json`, then run:

```bash
python -m credit_coordination.experiments plan --config configs/pilot.json --out /kaggle/working/credit_results/pilot
python -m credit_coordination.experiments run --config configs/pilot.json --device cuda --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results/pilot --max-hours 8 --resume
python -m credit_coordination.reporting --input /kaggle/working/credit_results/pilot --out /kaggle/working/credit_results/pilot/report --archive
```

Package creation and clean-extraction CPU verification from the upstream repository root:

```powershell
python 09_credit_coordination/scripts/package_for_kaggle.py --out credit_coordination_kaggle.zip
python 09_credit_coordination/scripts/verify_package.py --zip credit_coordination_kaggle.zip
```
