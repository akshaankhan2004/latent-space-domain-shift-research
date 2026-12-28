# Latent-Space Domain-Shift Research

Reproducible PyTorch code for a simple research question:

> Can FID measured in a classifier's latent space predict how its accuracy changes under domain shift?

This repository evaluates the saved ResNet-18 checkpoint. It does not retrain the model.

## Final experiment

The final result is intentionally narrow and easy to reproduce:

1. Load the saved CIFAR-10 ResNet-18 weights.
2. Extract penultimate-layer features from the clean CIFAR-10 test set.
3. Add Gaussian noise at 11 evenly spaced levels from 0.0 to 1.0 to the same 500-image sample.
4. Measure classification accuracy and latent-space FID at each level.
5. Fit a linear calibration using alternating noise levels and report error on the held-out levels.

The committed result is shown in one plot:

![FID versus accuracy under Gaussian noise](results/figures/fid_vs_accuracy_gaussian.png)

FID rises as the noise severity increases while accuracy falls. In this final run, the held-out calibration error is MAE **0.035** (3.5 percentage points), RMSE **0.042**, and R² **0.973**; the full-sweep Pearson correlation is **−0.989**. This is the most accurate/current finding supported by the final saved-weight experiment in this repository. Exact values are in [`results/metrics/fid_gaussian_summary.json`](results/metrics/fid_gaussian_summary.json), with one raw row per noise level in [`results/metrics/fid_gaussian.jsonl`](results/metrics/fid_gaussian.jsonl).

This is an exploratory calibration result, not a claim that FID alone replaces labeled evaluation on every dataset or shift. The error is held out within this one Gaussian-noise sweep.

## Methods tried and archived experiments

The package also contains implementations of MMD, Gaussian 2-Wasserstein distance, latent-space geometry, topology-related metrics, and k-nearest-neighbor estimators. Earlier multi-metric outputs are retained under [`results/experiments/`](results/experiments/) for traceability. Their simple actual-versus-FID-predicted classification accuracy and regression MSE plots are grouped by noise type in [`results/experiments/figures/`](results/experiments/figures/). They are not presented as final findings. FID is the only headline result in this version.

## Reproduce the result

The Docker image includes `gdown`, so the complete setup and run can be done in one command. It downloads the public [Google Drive weights folder](https://drive.google.com/drive/folders/1uyo9pKfZ4564fBdfSgCNUIb_l91LMmJI?usp=sharing) only when the ResNet-18 checkpoint is not already present.

Build the CPU Docker image:

```bash
docker build --platform linux/amd64 -t domain-shift-research:local .
```

Run the FID-only sweep and download the weights automatically:

```bash
docker run --rm --platform linux/amd64 \
  -v "$PWD/data:/workspace/data" \
  -v "$PWD/results:/workspace/results" \
  -v "$PWD/original_source:/workspace/original_source" \
  domain-shift-research:local \
  sh -lc '\n+    checkpoint="/workspace/original_source/Resnet18_CIFAR10_88.88%.pth"\n+    if [ ! -f "$checkpoint" ]; then\n+      gdown --folder "https://drive.google.com/drive/folders/1uyo9pKfZ4564fBdfSgCNUIb_l91LMmJI?usp=sharing" -O /workspace/original_source\n+      checkpoint="$(find /workspace/original_source -name "Resnet18_CIFAR10_88.88%.pth" -print -quit)"\n+    fi\n+    test -n "$checkpoint"\n+    python scripts/run_fid_noise_experiment.py \
      --checkpoint "$checkpoint" --data-root data/cifar10 --output-dir results/metrics \
      --result-stem fid_gaussian --noise-points 11 --noise-images 500 \
      --batch-size 128 --workers 0 --device cpu\n+  '
```

Generate the single plot and error summary:

```bash
docker run --rm --platform linux/amd64 \
  -v "$PWD/results:/workspace/results" \
  domain-shift-research:local \
  python scripts/plot_fid_results.py results/metrics/fid_gaussian.jsonl
```

The Python code chooses CUDA, then Apple MPS, then CPU when `--device auto` is used. Docker uses CPU for portability.

## Repository layout

```text
src/domain_shift/                    Core data, model, feature, and metric code
scripts/run_fid_noise_experiment.py  Reproducible final FID sweep
scripts/plot_fid_results.py          One clean plot plus held-out error summary
results/metrics/                     Committed JSONL/CSV results
results/figures/                     The final PNG plot
weights_for_google_drive/            Weight manifest; binaries stay out of Git
tests/                               Deterministic metric tests
```

## Verification

```bash
python -m pip install -e ".[test]"
PYTHONPATH=src pytest
```
