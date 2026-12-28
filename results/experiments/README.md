# Archived experiments

These files are retained for reproducibility and research traceability. They contain the earlier compact multi-metric classification runs (including MMD and Wasserstein distance) and are not the final finding presented in the root README.

The final version uses the denser Gaussian-noise sweep in [`../metrics/`](../metrics/) and reports FID only in the headline result.

The archived noise-type figures are intentionally simple. Classification folders under [`figures/`](figures/) contain an `accuracy.png` plot with two lines:

- actual classification accuracy
- FID-method predicted classification accuracy

If regression outputs are supplied to the plotting script, the corresponding regression folders contain `error.png` with actual and FID-predicted regression error. Classification error is not used here; error refers to regression, as in the research question.
