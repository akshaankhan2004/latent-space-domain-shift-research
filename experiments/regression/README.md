# Regression: Age Prediction on UTKFace

**Question.** Does the method also estimate the error of a regression model?

**Setup.** Two networks predict age from a face. The reference is 2,000 images, the calibration uses 1,000 images with artificial noise at 20 levels, and the estimates are tested on another 1,000. Performance is the mean squared error (MSE). A noise type that is tested is left out of the calibration.

| Model | Parameters | Clean MSE | Mean MSE under noise | Average error of the estimate | R² of the estimate |
|:--|--:|--:|--:|--:|--:|
| ResNet-18-like | 11.3 M | 9.3 | 1,267 | 72 (6%) | 0.99 |
| ResNet-10-like | 11,649 | 202.7 | 2,020 | 1,378 (68%) | −0.09 |

The method needs a model that has learned the task. The larger network follows the FID closely. The small one predicts age poorly even on clean faces, and its FID does not track its error.

![FID against MSE](figures/fid_vs_performance.png)

![Error by number of images](figures/error_by_number_of_images.png)

## Comparison of methods, average error in MSE

| Model | FID | KNN distance | Magnitude Dim. | 2NN | PHDim | PCA spectrum |
|:--|--:|--:|--:|--:|--:|--:|
| ResNet-18-like | **72** | 103 | 461 | 559 | 745 | 799 |
| ResNet-10-like | **1,378** | 1,607 | 1,982 | 1,984 | 1,632 | 1,537 |

Every noise separately: [`comparison.md`](data/comparison.md).

## ResNet-18-like

The training faces form a line from young to old. Noise pushes new faces towards the old end: under the strongest Gaussian noise, their mean estimated age rises from 33 to 77 years, although their true mean age is 34.

![Latent space](figures/resnet-18-like_latent_space.png)
![Artificial noise](figures/resnet-18-like_artificial_noise.png)

## ResNet-10-like

This small network orders the ages less clearly. The map also shows why FID fails for it: from Gaussian noise level 0.4 to 1, the faces leave the training data almost completely and FID rises from 62 to 305, but the MSE falls from 1,863 to 600.

![Latent space](figures/resnet-10-like_latent_space.png)
![Artificial noise](figures/resnet-10-like_artificial_noise.png)
