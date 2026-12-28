# Estimating Model Performance under Domain Shift using Latent-Space Geometry

Research software for estimating classification accuracy and regression MSE on
unlabeled shifted domains from neural-network representations.

## Refactor status

This repository is being migrated incrementally from the supplied notebook
archive. The original source is preserved locally under `original_source/` and
the audit and implementation mapping are documented in
[`docs/ORIGINAL_CODEBASE_AUDIT.md`](docs/ORIGINAL_CODEBASE_AUDIT.md).

The first migrated components are the distribution and geometry metrics plus
checkpoint-compatible CIFAR classifier definitions. They preserve the formulas,
layer names, and forward behavior of the source notebooks. Full experiment
entry points, data configuration, result serialization, and Docker support are
still pending and are intentionally not presented as complete.

## Installation

```bash
python -m pip install -e ".[test]"
```

The core package uses PyTorch, NumPy, scikit-learn, Pillow, and the Python
standard library. SciPy, SHAP, GUDHI, and Ripser are not required. Dataset paths
and checkpoint locations are supplied at runtime, so no machine-specific paths
are part of the package.

## Download datasets

```bash
PYTHONPATH=src python scripts/download_data.py cifar10c --root data/cifar10-c
```

CIFAR-10 is downloaded automatically by torchvision. UTKFace's official page
may require a manual or browser-mediated download; after obtaining an archive,
pass its direct URL:

```bash
PYTHONPATH=src python scripts/download_data.py utkface \
  --root data/utkface --url '<direct-archive-url>'
```

## Run experiments with saved weights

Training is skipped by default. Supply one of the preserved checkpoints:

```bash
PYTHONPATH=src python -m domain_shift.experiments.classification \
  --checkpoint original_source/Research-Akshaan/Classification/weights/Resnet18_CIFAR10_88.88%.pth \
  --corruption gaussian --severity 1 --download-cifar10c
```

For UTKFace regression, use the supplied age-regressor checkpoint and a local
UTKFace directory. The command evaluates the saved model without retraining.

## Tests

```bash
pytest
```

The current tests use small deterministic synthetic arrays and are designed to
check equivalence of the first extracted metrics. The local bundled runtime
used during this initial pass does not include SciPy, scikit-learn, or pytest,
so test execution remains pending dependency installation.

## Research scope

The supplied work covers CIFAR-10/CIFAR-10-C classification and UTKFace plus
synthetic regression experiments. Metrics include FID, MMD, Wasserstein,
Magnitude Dimension, PH dimension, graph geometry, intrinsic dimension,
neighbourhood overlap, and k-NN distances. Reported findings remain attributed
to the supplied research notes until representative experiments are rerun from
the refactored code.

The completed saved-weight evaluation and generated figures are documented in
[results/README.md](results/README.md).

## Local interactive research platform

The interactive platform runs fully with Docker Compose using the checkpoint
already preserved under `original_source`:

```bash
docker compose up --build
```

Open [http://localhost:5173](http://localhost:5173) for the frontend and
[http://localhost:8000/docs](http://localhost:8000/docs) for the FastAPI
documentation. The backend uses the existing saved-weight model and selects
CUDA, MPS, or CPU through `--device auto` when the runtime supports it. The
provided Docker image is CPU-only; Docker Desktop on Apple Silicon does not
provide native MPS access to this container.

To use a downloaded GitHub checkpoint instead, mount it under `checkpoints/`
and set `DOMAIN_SHIFT_CHECKPOINT` in `.env` or the Compose environment.

### Download model weights

The project checkpoints are available in the public [Google Drive weights
folder](https://drive.google.com/drive/folders/1uyo9pKfZ4564fBdfSgCNUIb_l91LMmJI?usp=sharing).
Download the required `.pth` file and follow the placement instructions in
[`weights_for_google_drive/README.md`](weights_for_google_drive/README.md).

## Device selection

Experiments default to `--device auto`, selecting CUDA when available, then
Apple MPS, then CPU. Use `--device cuda`, `--device mps`, or `--device cpu` to
override the automatic choice.
