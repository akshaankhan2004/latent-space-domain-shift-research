# Final result: FID versus accuracy

This folder contains the final saved-weight evaluation only. The model is a ResNet-18 classifier evaluated on CIFAR-10 with Gaussian image noise. No training or weight updates are performed.

## Experiment

- 11 Gaussian noise levels: 0.0, 0.1, ..., 1.0
- 500 fixed CIFAR-10 test images at every level
- FID computed between clean and noisy penultimate-layer features
- Accuracy measured on the same noisy images
- Linear calibration fit on alternating levels and evaluated on the held-out levels

The main output is [`figures/fid_vs_accuracy_gaussian.png`](figures/fid_vs_accuracy_gaussian.png). It shows the direction of the relationship and reports held-out MAE, RMSE, and R² on the figure. The final run gives MAE **0.035**, RMSE **0.042**, R² **0.973**, and Pearson correlation **−0.989**.

Exact records are available in [`metrics/fid_gaussian.jsonl`](metrics/fid_gaussian.jsonl) and [`metrics/fid_gaussian.csv`](metrics/fid_gaussian.csv). The numerical error summary is in [`metrics/fid_gaussian_summary.json`](metrics/fid_gaussian_summary.json).

Other metrics remain implemented for future experiments. Earlier multi-metric outputs are archived in [`experiments/`](experiments/) and are not included in this final results presentation.
