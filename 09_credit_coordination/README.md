# Credit Coordination experiment package

This is a patch-only experimental package for the frozen theory. It includes the original residual-MLP runner, an objective-matched CNN3/6/9/12 and fixed-shape residual-CNN/ResNet18/56 runner, real CIFAR-10/100 and Tiny ImageNet training loaders, and an explicit post-freeze held-out evaluator. Native baseline source trees are fetched at pinned commits into a separate directory and are never bundled; the audited repositories do not include a license file.

## Local CPU verification

From this directory:

```bash
python -m pip install -r requirements-extra.txt
python -m pytest -q tests
python -m credit_coordination.verification --device cpu --dtype float64 --out results/verification
python -m credit_coordination.experiments plan --config configs/smoke.json --out results/smoke
python -m credit_coordination.experiments run --config configs/smoke.json --device cpu --out results/smoke
python -m credit_coordination.reporting --input results/smoke --out results/smoke/report --archive
```

The synthetic dataset is an explicit smoke-only fixture; research configs never fall back to it. CIFAR loaders use attached torchvision-format files without implicit download. Tiny ImageNet uses `wnids.txt`, train folders, and `val_annotations.txt` with one class mapping. `configs/cnn_arch_smoke.json` trains every registered CNN/ResNet adapter for a tiny CPU smoke. `credit_coordination.experiments` dispatches MLP, CNN, SGR and pinned native methods from common experiment configs. CNN spectral, grouped-horizon, and matched-norm/HVP paths are configured in `e4_cnn3_spectral.json`, `e5_cnn12_grouped.json`, and `e7_cnn_oracle.json`.

## Kaggle

The Kaggle notebook clones the public patch-only repository directly (enable Internet for the clone step). Alternatively, create the private patch-only ZIP from the repository root and attach it as a Kaggle input:

```bash
python 09_credit_coordination/scripts/package_for_kaggle.py --out credit_coordination_kaggle.zip
```

Enable CUDA and attach data. The notebook `notebooks/kaggle_experiments.ipynb` inspects the Kaggle image, clones this repository, runs CPU verification, executes synthetic and CIFAR GPU smoke checks, prepares pinned baseline source when selecting `e8_native_baselines`, plans, runs, resumes supported adapters, reports results and creates an archive. It does not replace Kaggle's CUDA PyTorch. Its default profile remains the tiny synthetic smoke; select a CIFAR experiment explicitly after reviewing the plan.

Equivalent commands after extraction into `/kaggle/working/credit-coordination/09_credit_coordination`:

```bash
python -m pytest -q tests
python -m credit_coordination.verification --device cpu --dtype float64 --out /kaggle/working/credit_results/verification
python -m credit_coordination.experiments plan --config configs/smoke.json --out /kaggle/working/credit_results
python -m credit_coordination.experiments run --config configs/smoke.json --device cuda --out /kaggle/working/credit_results
python -m credit_coordination.experiments plan --config configs/gpu_smoke.json --out /kaggle/working/credit_results/gpu_smoke
python -m credit_coordination.experiments run --config configs/gpu_smoke.json --device cuda --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results/gpu_smoke
python -m credit_coordination.experiments run --config configs/pilot.json --device cuda --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results --max-hours 8 --resume
python -m credit_coordination.experiments run --config configs/paper_core.json --devices cuda:0,cuda:1 --workers 2 --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results --max-hours 8 --resume
python scripts/prepare_baselines.py --dest /kaggle/working/baselines --only ffa-theory --only deeperforward
python -m credit_coordination.experiments run --config configs/e8_native_baselines.json --devices cuda:0,cuda:1 --workers 2 --baseline-source-root /kaggle/working/baselines/ffa-theory --deeperforward-source-root /kaggle/working/baselines/deeperforward --data-root /kaggle/input/cifar10 --out /kaggle/working/credit_results/e8_native --max-hours 8
python -m credit_coordination.reporting --input /kaggle/working/credit_results --out /kaggle/working/credit_results/report --archive
```

`--seeds 0,1` and `--depths 4,32` restrict the manifest. Use the same output root/config to resume epoch-boundary checkpoints. `--max-hours` reserves two minutes for checkpoint and cleanup. CUDA requests fail instead of silently using CPU. `configs/lr_sensitivity.json` compares fixed and depth-scaled learning rates; `configs/interventions.json` enables matched-norm, directional-curvature, selected-batch goodness-Gram, and metric-weight controls. Full campaign runs are never launched by packaging or verification.

## Scope

The objective-matched CNN adapters and SGR runner are explicit adaptations; native BP/FFA/SymBa/Layer Collaboration/LPredSim and DeeperForward preserve their external training objectives. Native upstream FFA entry points currently save final state but do not expose an epoch-resume API. CIFAR/Tiny ImageNet GPU runs and all research conclusions remain pending until executed on Kaggle. Do not interpret tiny synthetic smoke values as model-performance evidence.
