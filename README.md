# Estimating Model Performance under Domain Shift using Latent-Space Geometry

Research code developed under the guidance of **Prof. Abhirup Ghosh, University of Birmingham**.

This project asks whether a model's latent-space distribution shift can estimate its performance on shifted data without retraining the model.

## Research question

Can Frechet Inception Distance (FID), measured between clean and shifted penultimate-layer features, predict classification accuracy and regression error as corruption increases?

## Methodology

- Load the trained ResNet checkpoint; no model retraining is required.
- Extract penultimate-layer features from a fixed CIFAR-10 evaluation sample.
- Add Gaussian corruption at 11 levels from 0.0 to 1.0.
- Compute FID against the clean feature distribution and measure accuracy.
- Fit a degree-one FID calibration on alternating levels and evaluate it on held-out levels.

The wider study also investigated 2NN/PHDim/PCA-style geometry, MMD, Wasserstein distance, k-nearest-neighbour distances, and regression MSE. Those are retained as experiments; FID is the final headline result because it gives the clearest relationship in the completed saved-weight evaluation.

## Main finding

FID increases as the input distribution moves away from the clean domain, while classification accuracy decreases. The final Gaussian sweep gives a held-out MAE of **3.52 percentage points**, RMSE **4.21 percentage points**, and R² **0.973**. The full sweep has Pearson correlation **−0.989**.

![FID versus accuracy regression](results/figures/fid_vs_accuracy_gaussian.png)

The figure follows the research-note format: observed points, a degree-one regression line, the fitted equation, R², and prediction error. The exact records and summary are in [`results/metrics/`](results/metrics/).

## Classification and regression outputs

The supporting plots show actual performance and FID-based prediction against noise level from 0 to 1. Accuracy is used for classification; error means MSE for regression.

### Classification accuracy

| Noise type | Plot |
|---|---|
| Gaussian | ![Gaussian classification accuracy](results/experiments/figures/gaussian/accuracy.png) |
| Uniform | ![Uniform classification accuracy](results/experiments/figures/uniform/accuracy.png) |
| Salt and pepper | ![Salt and pepper classification accuracy](results/experiments/figures/salt_and_pepper/accuracy.png) |
| Speckle | ![Speckle classification accuracy](results/experiments/figures/speckle/accuracy.png) |

### Regression error

The regression figures use the completed ResNet-18 notebook outputs supplied with the project and plot actual MSE against FID-predicted MSE for each corruption type.

| Noise type | Plot |
|---|---|
| Gaussian | ![Gaussian regression error](results/experiments/figures/gaussian/error.png) |
| Uniform | ![Uniform regression error](results/experiments/figures/uniform/error.png) |
| Salt and pepper | ![Salt and pepper regression error](results/experiments/figures/salt_and_pepper/error.png) |
| Speckle | ![Speckle regression error](results/experiments/figures/speckle/error.png) |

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

## Repository layout

```text
src/domain_shift/                    Core data, model, feature, and metric code
scripts/run_fid_noise_experiment.py  Final FID sweep
scripts/plot_fid_results.py          Research-style FID regression plot
results/metrics/                     Final JSONL, CSV, and summary
results/figures/                     Final headline figure
results/experiments/                 Supporting classification and regression outputs
weights_for_google_drive/            Weight manifest; binaries stay out of Git
tests/                               Deterministic metric tests
```

## Verification

```bash
python -m pip install -e ".[test]"
PYTHONPATH=src pytest
```
