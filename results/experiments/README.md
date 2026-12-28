# Archived experiments

These files are retained for reproducibility and research traceability. They contain the earlier compact multi-metric classification runs (including MMD and Wasserstein distance) and are not the final finding presented in the root README.

The final version uses the denser Gaussian-noise sweep in [`../metrics/`](../metrics/) and reports FID only in the headline result.

The archived noise-type figures are intentionally simple. Classification folders under [`figures/`](figures/) contain an `accuracy.png` plot with two lines over 11 noise levels from 0.0 to 1.0:

- actual classification accuracy
- FID-method predicted classification accuracy

The regression folders also contain `error.png`, generated from the completed ResNet-18 notebook outputs, with actual and FID-predicted MSE. Classification error is not used here; error refers to regression, as in the research question. The notebook output contains 400 rows across the four noise types. The regression figures are preserved notebook outputs rather than a new raw-image rerun because the supplied UTKFace download is not part of this repository.
