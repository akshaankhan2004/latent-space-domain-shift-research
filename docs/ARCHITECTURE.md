# Refactoring Architecture

The refactor is intentionally incremental. The original notebooks remain the
reference implementation until each extracted component has an equivalence
test and a source mapping.

```text
src/domain_shift/
├── data/          # CIFAR-10/CIFAR-10-C, UTKFace, and synthetic loaders
├── models/        # Original architectures and checkpoint-compatible loaders
├── features/      # Penultimate-layer extraction and batching
├── metrics/       # Distribution, geometry, topology, Magnitude, and k-NN metrics
├── estimation/    # Accuracy/MSE calibration models and evaluation
├── evaluation/    # Structured result records, serialization, and comparisons
└── utils/         # Device selection, seeds, configuration, and logging
```

The current migrated package is deliberately dependency-light:

- `metrics/distribution.py` preserves the original sample-statistics, Gaussian
  FID, RBF MMD, and Gaussian 2-Wasserstein formulas.
- `metrics/geometry.py` preserves L2 normalization, TWO-NN, PCA dimension,
  k-NN indices, and label-overlap calculations.
- `data/` contains CIFAR-10/CIFAR-10-C/artificial-noise and UTKFace adapters.
- `models/` contains checkpoint-compatible ResNet, CNN, ANN, and age-regressor
  definitions plus a safe loader.
- `features/` contains batched penultimate-layer extraction and classifier
  evaluation.
- `estimation/` contains linear and polynomial accuracy/MSE calibration models.
- `evaluation/` serializes JSONL and CSV result records.
- `tests/` uses small deterministic arrays and checks metric behavior.

The original notebooks remain the scientific reference for components that
need optional dependencies or additional equivalence tests, particularly the
large PH/ripser/GUDHI analyses and the full regression notebook sweeps. The
committed CLI and result files document exactly which experiments have been
rerun from the available data and checkpoints.

No experiment parameter, seed, preprocessing rule, architecture, or result is
changed by this architecture proposal.

The normal command path loads the supplied checkpoint files. Training is not
run unless a future explicit training command is added; this avoids spending
time or changing weights when saved weights already exist.
