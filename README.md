# Credit Coordination in Forward-Forward Learning

Patch-only research implementation for **The Price of Discoordination: A Geometric Theory of Deep Local Learning**.

This repository contains the new `09_credit_coordination` experiment package and does not mirror the upstream `ffa-theory` source tree. The upstream clone has no license file, so its existing implementation is not redistributed here. The theory-aligned residual MLP is a new analysis adaptation; see the implementation report for scope and unimplemented experiments.

## Kaggle quick start

1. Create a Kaggle notebook from [`09_credit_coordination/notebooks/kaggle_experiments.ipynb`](09_credit_coordination/notebooks/kaggle_experiments.ipynb).
2. Enable Internet for the notebook's `git clone` cell and enable a GPU accelerator.
3. Attach CIFAR-10 in torchvision format as a Kaggle input and set `DATA_ROOT` in the notebook to its path.
4. Run the notebook through the V1–V3 checks and the L=4/32 CIFAR GPU smoke. Review all six statuses before changing `PROFILE` to `pilot`.
5. Review the printed pilot manifest, then run the campaign cell. Outputs and epoch-boundary checkpoints go under `/kaggle/working/credit_results`.

The GPU smoke tests the theory-aligned MLP only. Native upstream CNN/ResNet comparisons and the matched-norm, spectral, and locality interventions are not implemented. Do not treat smoke results as research findings.

## Local CPU checks

```bash
cd 09_credit_coordination
python -m pip install -r requirements-extra.txt
python -m pytest -q tests
python -m credit_coordination.verification --device cpu --dtype float64 --out results/verification
```

See [`09_credit_coordination/README.md`](09_credit_coordination/README.md) and [`IMPLEMENTATION_REPORT.md`](09_credit_coordination/IMPLEMENTATION_REPORT.md) for exact profiles, launch commands, and limitations.
