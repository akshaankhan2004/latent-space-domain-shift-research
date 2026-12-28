# Original Codebase Audit

## Scope and interpretation

This audit covers the supplied `Research-Akshaan.zip`, `Discussions.docx`, and
`Research papers Learnings.docx`. The Word documents are research notes and
findings; they are treated as evidence about the intended methodology and
reported observations, not as executable instructions. The pasted task prompt
is the governing implementation brief.

The original archive is preserved locally at `original_source/Research-Akshaan/`
and remains available in its original form at `/Users/apple/Downloads/Research-Akshaan.zip`.
No original notebook, checkpoint, array, figure, or PDF has been modified.

## Inventory

The archive contains:

- 9 Jupyter notebooks and no standalone Python source files.
- 10 PyTorch checkpoint files (`.pth`).
- 2 NumPy reference arrays (`ref_mu.npy`, `ref_sigma.npy`).
- 1 classification requirements file.
- 1 PDF discussion export.
- 1 classification image (`SCORE.jpeg`).
- 400 regression log-log JPEG figures.
- macOS metadata entries (`__MACOSX/` and `.DS_Store`) that are not research code.

The notebooks contain approximately 11,402 lines of code across 162 code cells.
The supplied project has no package configuration, test suite, structured
configuration, or command-line experiment entry point.

## File-by-file findings

### Classification

| Original file | Objective and workflow | Reusable implementation | Outputs / dependencies |
| --- | --- | --- | --- |
| `Classification/code.ipynb` | Main CIFAR-10/CIFAR-10-C latent-space study. Defines the custom ResNet18, penultimate-layer feature extraction, label-cluster and global geometry analyses, distribution distances, graph metrics, intrinsic dimension, PH dimension, and accuracy-estimation analyses. | Highest-priority extraction source. Contains `ResNet18`, `FeatureExtractor`, normalization/outlier helpers, FID, MMD, Wasserstein, k-NN graph, geodesic, spectral, TWO-NN, PCA, neighbourhood overlap, PH dimension, and regression helpers. | Uses PyTorch/torchvision, SciPy, scikit-learn, `ripser`, `gudhi`, plotting libraries, and `shap` in later analysis cells. Model weights are under `Classification/weights/` and `test_weights_phd_fid/`. |
| `Classification/FID_MagDIM_correlation.ipynb` | Correlates CIFAR-10 domain-shift accuracy with FID and Magnitude Dimension; includes combined estimators and feature-selection/regression analysis. | Duplicates the custom ResNet18, feature extractor, FID/statistics, Magnitude Dimension, robust scoring, and k-NN distance helpers. | Primarily in-memory analyses; depends on the same CIFAR-10/CIFAR-10-C data and checkpoints. |
| `Classification/FID_artificial_noise_experiment.ipynb` | Calibrates performance estimation using artificial noise and evaluates several classifier architectures. | Defines ResNet10, CNN, ANN, training/evaluation, FID, PH dimension, and multi-noise dataset helpers. | Saves model state dictionaries when training is enabled; uses PyTorch, CIFAR-10, SciPy, `gudhi`, and scikit-learn. |
| `Classification/FID_fail_experiments.ipynb` | Small synthetic studies of FID failure modes, including translated/rotated point clouds and diagonal covariance cases. | `compute_distribution_stats`, `compute_fid`, point-cloud generators, and rotation helpers. | Plots only; useful as an explicitly exploratory analysis module. |

### Regression

| Original file | Objective and workflow | Reusable implementation | Outputs / dependencies |
| --- | --- | --- | --- |
| `Regression/FID_image_regression_correlation_resnet10_like.ipynb` | UTKFace age regression using a ResNet10-like model, artificial image noise, latent features, FID, and MSE-vs-FID fitting. | UTKFace dataset loader, age regressor, training/evaluation, FID, and multi-noise dataset helpers. | Depends on a local UTKFace directory, PyTorch/torchvision, PIL, SciPy, and scikit-learn. Includes a ResNet10-like checkpoint. |
| `Regression/FID_image_regression_correlation_resnet18_like.ipynb` | Same research question with a ResNet18-like age regressor; expands to Magnitude/Correlation/Information Dimension, k-NN distances, MLP predictors, feature importance, and plots. | Dataset/model/training helpers, FID, dimensional metrics, average k-NN distance, beta-kNN, and analysis plotting. | Saves 400 `log-log_curve/combined_*.jpg` figures; uses PyTorch, PIL, SciPy, scikit-learn, pandas, `shap`, and a ResNet18-like checkpoint. |
| `Regression/MagDim_related_testing.ipynb` | Tests Magnitude Dimension, regression/classification toy models, average k-NN and beta-kNN features, imbalanced samples, and feature-importance methods. | Magnitude helpers, small neural networks, k-NN distance helpers, imbalanced subset generation, permutation/SHAP/gradient importance. | Exploratory; requires PyTorch, SciPy, scikit-learn, `shap`, and in-memory datasets. |
| `Regression/FID_artificial_dataset_correlation.ipynb` | Generates artificial sine-function regression datasets with multiple noise types, trains a regressor, and relates MSE to FID/Magnitude Dimension. | `MultiNoiseDataset`, training/evaluation, artificial-data generation, FID, box-counting dimension, Magnitude Dimension, and `RegressionNet`. | Exploratory synthetic experiment; plotting and in-memory results, no structured result files. |

### Additional topology notebook

| Original file | Objective | Reusable implementation |
| --- | --- | --- |
| `ph0_distance_exp.ipynb` | Experiments with a PH0 curve-area distance between clustered point clouds, including class-count comparisons and translation limitations. | Point-cloud generation, centering, PH0 curve, and curve-area distance helpers. |

## Research notes incorporated into the audit

The supplied notes describe a ResNet18 trained on CIFAR-10 with a reported
88.88% test accuracy. They report that corruption generally increases FID,
MMD, and Wasserstein distance and decreases accuracy; PH dimension and
ground-truth neighbourhood overlap were reported as promising classification
signals. Magnitude Dimension was reported as competitive with FID for
classification, while FID and average k-NN distance were the strongest
regression signals in the documented experiments. The notes also explicitly
record non-consistent metrics, FID failure cases, imbalance limitations, CORAL
and mean-shift exploratory work, and unfinished future work. These claims are
preserved as reported observations, not independently revalidated results.

## Implementation mapping

| Original implementation | Planned destination | Status |
| --- | --- | --- |
| Distribution statistics, FID, MMD, Gaussian Wasserstein | `src/domain_shift/metrics/distribution.py` | Initial extraction complete; deterministic tests added |
| L2 normalization, TWO-NN, PCA dimension, k-NN overlap | `src/domain_shift/metrics/geometry.py` | Initial extraction complete; deterministic tests added |
| Custom ResNet variants and penultimate feature extraction | `src/domain_shift/models/` and `src/domain_shift/features/` | Classification models and generic feature extractor initially extracted; checkpoint compatibility tests pending |
| PH dimension and PH0 distance | `src/domain_shift/metrics/topology.py` and exploratory experiment module | Pending optional-dependency extraction |
| Magnitude Dimension and beta-kNN | `src/domain_shift/metrics/magnitude_dimension.py` and `knn.py` | Pending source-equivalence extraction |
| CIFAR-10/CIFAR-10-C loading and artificial noise | `src/domain_shift/data/` | Pending configurable loader extraction |
| Accuracy/MSE calibration regressors | `src/domain_shift/estimation/` | Pending extraction |
| Notebook workflows | `experiments/classification/`, `experiments/regression/`, and `notebooks/` | Pending component-by-component migration |
| Saved figures/checkpoints/reference arrays | `results/`, `artifacts/`, or external paths configured by the user | Preserve originals; do not commit large binaries by default |

## Audit findings and constraints

1. The same functions are redefined in multiple notebooks, sometimes with
   slightly different surrounding assumptions. They must not be consolidated
   blindly; each extraction needs a source-reference note and equivalence test.
2. Many paths and dataset assumptions are embedded in notebook cells or depend
   on the current working directory. Configuration migration must preserve the
   values while removing machine-specific paths.
3. The original code relies on optional heavy dependencies (`gudhi`, `ripser`,
   `shap`) that should remain optional for the core metric package.
4. No structured CSV/JSON result logs were supplied. Existing plots and
   in-memory notebook outputs should be treated as artifacts, not recreated or
   represented as fabricated tables.
5. Several claims in the Word documents are qualitative or marked as future
   work. They must not be presented as completed reproducible experiments in a
   README until their source outputs are mapped and rerun.
