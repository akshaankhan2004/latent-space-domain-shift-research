# Estimating Model Performance under Domain Shift using Latent-Space Geometry

Research code developed under the guidance of **Prof. Abhirup Ghosh, University of Birmingham**.

This project asks whether a model's latent-space distribution shift can estimate its performance on shifted data without retraining the model.

## Why this is useful

Labels are often unavailable when a deployed model encounters a new domain. A calibrated latent-space metric gives a fast warning that expected accuracy or regression quality is falling, using only the incoming inputs and the model's saved representation. This can support monitoring, dataset triage, and decisions about when labeled evaluation or adaptation is needed. The calibration itself is learned from labeled source-domain experiments; it is not a claim that labels are never needed.

## Research question

Can Frechet Inception Distance (FID), measured between clean and shifted penultimate-layer features, predict classification accuracy and regression error as corruption increases?

## Methodology

- Load the trained ResNet checkpoint; no model retraining is required.
- Extract penultimate-layer features from a fixed CIFAR-10 evaluation sample.
- Add Gaussian corruption at 11 levels from 0.0 to 1.0.
- Compute FID against the clean feature distribution and measure accuracy.
- Fit a degree-one FID calibration on alternating levels and evaluate it on held-out levels.

The wider study also investigates 2NN, PHDim, PCA spectrum dimension, MMD, and Wasserstein distance. These are organized under [`results/experiments/`](results/experiments/); FID remains the only headline figure here.

## Main finding

FID increases as the input distribution moves away from the clean domain, while classification accuracy decreases. The final Gaussian sweep gives a held-out MAE of **3.52 percentage points**, RMSE **4.21 percentage points**, and R² **0.973**. The full sweep has Pearson correlation **−0.989**.

### FID classification plots

The final FID result is shown separately for each artificial-noise family. Each plot compares measured accuracy with FID-predicted accuracy over 11 noise levels from 0 to 1.

| Gaussian | Uniform |
|---|---|
| ![FID Gaussian classification accuracy](results/experiments/fid/figures/gaussian/accuracy.png) | ![FID Uniform classification accuracy](results/experiments/fid/figures/uniform/accuracy.png) |

| Salt-and-pepper | Speckle |
|---|---|
| ![FID salt-and-pepper classification accuracy](results/experiments/fid/figures/salt_and_pepper/accuracy.png) | ![FID speckle classification accuracy](results/experiments/fid/figures/speckle/accuracy.png) |

### FID regression plots

For regression, the target is mean squared error rather than accuracy. These plots use the completed 400-row FID/MSE ResNet-18 notebook output and show the measured error alongside the FID-predicted error for each noise family.

| Gaussian | Uniform |
|---|---|
| ![FID Gaussian regression error](results/experiments/fid/figures/gaussian/error.png) | ![FID Uniform regression error](results/experiments/fid/figures/uniform/error.png) |

| Salt-and-pepper | Speckle |
|---|---|
| ![FID salt-and-pepper regression error](results/experiments/fid/figures/salt_and_pepper/error.png) | ![FID speckle regression error](results/experiments/fid/figures/speckle/error.png) |

The exact classification records and summaries are in [`results/metrics/`](results/metrics/), while the per-noise FID results are in [`results/experiments/fid/`](results/experiments/fid/).

### What the 800 points in the earlier plot mean

That earlier notebook plot is not an 800-point CIFAR-10 test set. It pooled **800 evaluated noisy subsets** from the artificial-noise calibration experiment: each point is one subset/noise-type/noise-level measurement with one FID value and one measured accuracy. The notebook then removed outliers using an IQR rule; in the shown run, all 800 remained. It fitted `logit(accuracy)` against FID, so the plot is a pooled calibration relationship rather than the 11-point final Gaussian sweep used here.

## Method comparison

The table reports held-out classification prediction MAE from the committed 11-level comparison sweep. Regression is shown separately in the FID plots above because its error is measured in MSE units rather than percentage points.

| Method | Gaussian classification MAE (%) | Uniform classification MAE (%) | Salt-and-pepper classification MAE (%) | Speckle classification MAE (%) |
|---|---:|---:|---:|---:|
| FID | 3.18 | 4.99 | 7.52 | 4.43 |
| Wasserstein | 4.77 | 5.84 | 2.96 | 9.23 |
| MMD | 20.08 | 23.55 | 7.04 | 21.36 |
| 2NN | 19.66 | 47.39 | 18.84 | 30.13 |
| PHDim | 43.59 | 17.64 | 12.20 | 25.36 |
| PCA spectrum | 7.31 | 7.88 | 11.59 | 22.48 |

Run every classification methodology and regenerate the table and per-method plots with:

```bash
python scripts/run_experiments.py \
  --checkpoint weights_for_google_drive/Resnet18_CIFAR10_88.88%.pth \
  --data-root data/cifar10 --noise-points 11 --noise-images 500 \
  --geometry-images 100 --device auto
```

Each methodology has its own folder with raw results, a summary, and one actual-versus-predicted plot per noise type. The comparison outputs are in [`results/experiments/`](results/experiments/).

The regression adapter in `scripts/run_experiments.py` regenerates the FID/MSE rows and all four per-noise regression plots from the supplied notebook.

## Reproduce the final result

Build the small CPU image:

```bash
docker build --platform linux/amd64 -t domain-shift-research:local .
```

Run the sweep. The command downloads the public Google Drive weights folder only when the checkpoint is missing:

```bash
docker run --rm --platform linux/amd64 \
  -v "$PWD/data:/workspace/data" \
  -v "$PWD/results:/workspace/results" \
  -v "$PWD/original_source:/workspace/original_source" \
  domain-shift-research:local sh -lc '
    checkpoint="/workspace/original_source/Resnet18_CIFAR10_88.88%.pth"
    if [ ! -f "$checkpoint" ]; then
      gdown --folder "https://drive.google.com/drive/folders/1uyo9pKfZ4564fBdfSgCNUIb_l91LMmJI?usp=sharing" -O /workspace/original_source
      checkpoint="$(find /workspace/original_source -name "Resnet18_CIFAR10_88.88%.pth" -print -quit)"
    fi
    test -n "$checkpoint"
    python scripts/run_fid_noise_experiment.py \
      --checkpoint "$checkpoint" --data-root data/cifar10 --output-dir results/metrics \
      --result-stem fid_gaussian --noise-points 11 --noise-images 500 \
      --batch-size 128 --workers 0 --device auto
    python scripts/plot_fid_results.py results/metrics/fid_gaussian.jsonl
  '
```

The code selects CUDA, then Apple MPS, then CPU when `--device auto` is used. Docker defaults to CPU for portability.

To run all six classification methodologies in one pass inside Docker, use the same checkpoint and mounts with:

```bash
docker run --rm --platform linux/amd64 \
  -v "$PWD/data:/workspace/data" \
  -v "$PWD/results:/workspace/results" \
  -v "$PWD/weights_for_google_drive:/workspace/weights_for_google_drive" \
  domain-shift-research:local \
  python scripts/run_experiments.py \
    --checkpoint /workspace/weights_for_google_drive/Resnet18_CIFAR10_88.88%.pth \
    --data-root /workspace/data/cifar10 --output-dir /workspace/results/experiments \
    --noise-points 11 --noise-images 500 --geometry-images 100 --device auto
```

## Repository layout

```text
src/domain_shift/                    Core data, model, feature, and metric code
scripts/run_fid_noise_experiment.py  Final FID sweep
scripts/run_experiments.py            All classification methodology sweeps
scripts/plot_fid_results.py           Research-style FID regression plot
results/metrics/                     Final JSONL, CSV, and summary
results/figures/                     Final headline figure
results/experiments/<method>/        Per-method results and plots
results/experiments/comparison.*     Cross-method MAE table
weights_for_google_drive/            Weight manifest; binaries stay out of Git
tests/                               Deterministic metric tests
```

## Verification

```bash
python -m pip install -e ".[test]"
PYTHONPATH=src pytest
```
