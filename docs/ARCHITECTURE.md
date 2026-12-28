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

The first migrated slice is deliberately dependency-light:

- `metrics/distribution.py` preserves the original sample-statistics, Gaussian
  FID, RBF MMD, and Gaussian 2-Wasserstein formulas.
- `metrics/geometry.py` preserves L2 normalization, TWO-NN, PCA dimension,
  k-NN indices, and label-overlap calculations.
- `tests/` uses small deterministic arrays and checks identity and reference
  behavior before larger notebook workflows are migrated.

Next extraction order:

1. checkpoint-compatible ResNet10/ResNet18/CNN/ANN models and feature extraction;
2. CIFAR-10/CIFAR-10-C data and artificial-noise loaders;
3. Magnitude Dimension, beta-kNN, graph, and NumPy PH0 topology metrics;
4. classification and regression estimation workflows;
5. YAML configuration, result serialization, CLI entry points, and Docker;
6. notebook wrappers and reproducibility documentation.

No experiment parameter, seed, preprocessing rule, architecture, or result is
changed by this architecture proposal.

The normal command path loads the supplied checkpoint files. Training is not
run unless a future explicit training command is added; this avoids spending
time or changing weights when saved weights already exist.
