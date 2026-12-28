# Saved-Weight Evaluation Results

This report uses the existing ResNet-18 checkpoint. No training or weight
updates were performed.

## Baseline

| Item | Value |
|---|---|
| Dataset | CIFAR-10 test split, 10,000 samples |
| Model | ResNet-18 |
| Checkpoint | `original_source/Research-Akshaan/Classification/weights/Resnet18_CIFAR10_88.88%.pth` |
| Environment | Docker, CPU-only PyTorch 2.2.2, torchvision 0.17.2 |
| Preprocessing | Original CIFAR-10 normalization |
| Accuracy | **87.70%** |
| FID | `7.73e-12` |
| MMD | `0.0` |
| Wasserstein | `2.78e-06` |

The checkpoint filename records `88.88%`; the independently reproduced clean
test-set evaluation is 87.70%.

## Artificial-noise sweep

This controlled robustness probe uses 100 images per point, seed 0, and noise
levels 0, 0.5, and 1.0. It is not a CIFAR-10-C evaluation.

| Noise | Level | Accuracy | FID | MMD | Wasserstein |
|---|---:|---:|---:|---:|---:|
| Gaussian | 0.0 | 90.0% | 116.909 | 0.009900 | 10.812 |
| Gaussian | 0.5 | 23.0% | 655.406 | 0.010100 | 25.601 |
| Gaussian | 1.0 | 15.0% | 760.275 | 0.010099 | 27.573 |
| Uniform | 0.0 | 94.0% | 123.359 | 0.009900 | 11.107 |
| Uniform | 0.5 | 34.0% | 413.702 | 0.010100 | 20.340 |
| Uniform | 1.0 | 18.0% | 759.394 | 0.010101 | 27.557 |
| Salt-and-pepper | 0.0 | 89.0% | 117.778 | 0.009901 | 10.853 |
| Salt-and-pepper | 0.5 | 11.0% | 1024.707 | 0.010101 | 32.011 |
| Salt-and-pepper | 1.0 | 10.0% | 1538.088 | 0.010099 | 39.218 |
| Speckle | 0.0 | 87.0% | 120.487 | 0.009901 | 10.977 |
| Speckle | 0.5 | 35.0% | 389.884 | 0.010101 | 19.745 |
| Speckle | 1.0 | 24.0% | 511.558 | 0.010100 | 22.618 |

The noise-domain distribution metrics use the original formulas and a
100-image sampled domain, while the clean baseline uses all 10,000 images.
Therefore, level-0 distribution metrics should not be read as exact zero-shift
estimates; accuracy is the more direct comparison for this compact sweep.

## Figures

- [Accuracy](figures/accuracy.png)
- [FID](figures/fid.png)
- [MMD](figures/mmd.png)
- [Wasserstein distance](figures/wasserstein.png)
- [Noise levels](figures/noise_level.png)

Raw metrics: [JSONL](metrics/classification_artificial_noise.jsonl) and
[CSV](metrics/classification_artificial_noise.csv).

## Reproduce

The experiment CLI defaults to automatic device selection. Add `--device cpu`
to reproduce the Docker-generated values exactly on CPU.
