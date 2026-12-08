# Baseline provenance audit

Audited local upstream checkout: `acb343c5b53149ca790b397b68433c18468f000e` of `https://github.com/Zhaoxian-Wu/ffa-theory`. The checkout contains no license file. Its source is not included in this patch package. A user-provided checkout is required for any adapter that imports its code. The existing `credit_coordination` runner currently implements the theory MLP only; the baselines below are **not integrated into that runner**.

| Entry point | Audited recipe in this checkout | Integration and verification |
|---|---|---|
| `03_cifar10_unified_benchmark/algos/bp.py` | CNN backbone and linear CE head, Adam, default lr 0.001, batch 128, 200 epochs, no augmentation. | Source inspected; native adapter and parity test pending. |
| `03_cifar10_unified_benchmark/algos/strict_local_ffa.py` | Detached CNN block inputs, per-block local heads, mean-squared goodness, detached midpoint, Adam per block, gradient clip 1, default head width 256; 10-class label overlay. | Source inspected; native adapter and parity test pending. |
| `03_cifar10_unified_benchmark/algos/vanilla_ffa.py` | Inspect canonical delegation to strict local entry rather than legacy global implementation. | Native adapter and parity test pending. |
| `03_cifar10_unified_benchmark/algos/symba.py` | Registered `train` uses strict block-local model, pairwise softplus with default alpha 4, per-block Adam. The file also contains a legacy global training function; it is a different path. | Source inspected; paper/reference parity and native adapter pending. |
| `03_cifar10_unified_benchmark/algos/layer_collab.py` | Per-block local heads, detached cumulative preceding goodness offsets, dynamic midpoint and per-block Adam. | Source inspected; native adapter and parity test pending. |
| `03_cifar10_unified_benchmark/algos/nokland_lpredsim.py` | Registry candidate. | Detailed audit and native adapter pending. |
| `04_cifar10_spectral_intervention/rank_control_intervention.py` | Spectral intervention reference; requires actual optimizer-update semantics audit. | Native adapter and parity test pending. |
| `05_cnn_locality_intervention/locality_block_sweep.py` | Native grouped local cross-entropy reference; distinct from grouped ranking. | Native adapter and parity test pending. |

The upstream benchmark entry points evaluate the official test set during training. They cannot be launched unchanged for validation-based tuning under the frozen experiment protocol. Native reproduction requires a controlled train/validation split and explicitly reserved test evaluation, while recording that protocol deviation.

DeeperForward: the [ICLR 2025 paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/7dd309df03d37643b96f5048b44da798-Paper-Conference.pdf) identifies [the authors' repository](https://github.com/tobysunsun/deeperforward). A separate local checkout was fetched at commit `f6f5e481a5fa97f89a73c9de3049f5239117ca35`; no license file was found. Its ResNet implementation uses per-layer AdamW and cosine schedulers, and its class-wise model code is different from the existing ranking FFA adaptation. The external-source smoke adapter ran TinyCNN for one synthetic update and an evaluation on CPU. Dataset integration, checkpointing, full experiment orchestration and native parity checks remain pending; this source is not bundled.

SGR: [Yang et al., Successive Gradient Reconciliation](https://raw.githubusercontent.com/mlresearch/v235/main/assets/yang24m/yang24m.pdf) identifies the relevant algorithm; an implementation has not yet been audited or integrated. The package does not implement SGR or a full DeeperForward campaign runner.

The external-source smoke adapter also executed upstream BP, strict vanilla FFA, SymBa, Layer Collaboration, and LPredSim using one synthetic training batch and a synthetic validation batch. Each returned `status=ok` on CPU. This establishes that their original training paths can be loaded and stepped; it does not integrate real datasets, checkpoint/resume or full campaign execution. The adapter deliberately avoids the official test set. Upstream logs label the fixture accuracy `test_acc`, but it is synthetic validation and is not a reported benchmark.
