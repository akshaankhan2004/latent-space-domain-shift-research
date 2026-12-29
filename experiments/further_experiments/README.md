# Further Experiments

All experiments use CIFAR-10 and CIFAR-10-C, small unlabelled samples, and corruptions that were not used in the calibration. Errors are average gaps in accuracy points. Unless stated otherwise, the model is ResNet-18 and an estimate uses 100 images.

## 1. Images from only one or two classes

A sample of 50 or 100 images from one class is small **and** biased. The usual FID fails here, because it compares one class with training data of all ten. Clean car images already look like a strong shift. They lie where the training images of cars lie, but far from the average of all ten classes:

![One class in latent space](figures/one_class_latent_space.png)

**Class-matched FID** uses the classes that the model itself predicts for the new images. It mixes the per-class training statistics in the same proportions and measures the distance to that mix. The new images need no labels, and the calibration is the usual one with all classes.

![Error by number of classes](figures/class_balance.png)

![Estimates for one class](figures/one_class_estimates.png)

**CIFAR-10-C, 100 images**

| Model | Classes | FID | Class-matched FID | Model confidence | No drop assumed | Same images labelled |
|:--|--:|--:|--:|--:|--:|--:|
| ResNet-18 | 1 | 33.6 | 9.3 | **8.4** | 18.1 | 2.7 |
| ResNet-18 | 2 | 23.5 | **7.0** | 7.8 | 16.6 | 2.9 |
| ResNet-18 | 5 | 8.0 | **4.8** | 7.6 | 17.0 | 3.2 |
| ResNet-18 | 10 | 4.1 | **3.8** | 7.8 | 17.0 | 3.3 |
| ResNet-10 | 1 | 38.5 | **12.3** | 30.8 | 20.9 | 3.0 |
| ResNet-10 | 2 | 29.9 | **9.7** | 28.6 | 17.9 | 3.3 |
| ResNet-10 | 5 | 13.0 | **5.0** | 23.9 | 18.2 | 3.5 |
| ResNet-10 | 10 | **3.2** | 3.3 | 23.1 | 18.1 | 3.7 |
| CNN | 1 | 38.0 | **12.6** | 26.1 | 18.9 | 3.0 |
| CNN | 2 | 30.5 | **10.1** | 23.3 | 16.3 | 3.6 |
| CNN | 5 | 14.2 | **6.9** | 22.3 | 16.0 | 3.7 |
| CNN | 10 | **5.5** | 5.7 | 21.0 | 15.6 | 3.7 |
| ANN | 1 | 23.7 | 16.9 | **15.2** | 17.0 | 3.1 |
| ANN | 2 | 13.4 | 10.6 | **9.2** | 11.0 | 3.8 |
| ANN | 5 | 6.3 | 5.6 | **5.4** | 6.3 | 3.7 |
| ANN | 10 | 2.0 | **1.7** | 2.5 | 2.6 | 3.8 |

**Artificial noise, 100 images**

| Model | Classes | FID | Class-matched FID | Model confidence | No drop assumed | Same images labelled |
|:--|--:|--:|--:|--:|--:|--:|
| ResNet-18 | 1 | 28.3 | 17.7 | **14.4** | 47.4 | 2.2 |
| ResNet-18 | 2 | 20.3 | 12.3 | **11.5** | 48.2 | 2.8 |
| ResNet-18 | 5 | 10.7 | **6.9** | 8.2 | 46.6 | 3.0 |
| ResNet-18 | 10 | 4.3 | **3.3** | 7.5 | 46.3 | 3.3 |
| ResNet-10 | 1 | 29.6 | **16.0** | 35.2 | 46.8 | 2.1 |
| ResNet-10 | 2 | 23.0 | **11.9** | 28.8 | 43.7 | 2.5 |
| ResNet-10 | 5 | 11.6 | **6.6** | 25.2 | 43.3 | 2.9 |
| ResNet-10 | 10 | **2.9** | 5.2 | 23.0 | 42.9 | 3.2 |
| CNN | 1 | 29.5 | **15.3** | 19.1 | 42.7 | 2.5 |
| CNN | 2 | 23.6 | **12.0** | 14.8 | 39.9 | 2.9 |
| CNN | 5 | 11.7 | **6.5** | 10.8 | 39.0 | 3.4 |
| CNN | 10 | **3.8** | 4.8 | 8.4 | 38.2 | 3.4 |
| ANN | 1 | 24.1 | 18.3 | **18.1** | 19.3 | 3.1 |
| ANN | 2 | 14.4 | **12.0** | 12.1 | 13.4 | 3.4 |
| ANN | 5 | 6.8 | **6.5** | 8.1 | 8.8 | 3.9 |
| ANN | 10 | **2.7** | **2.7** | 5.2 | 5.9 | 3.8 |

"No drop assumed" trusts the clean accuracy. "Same images labelled" is the error made by labelling the sample and counting; it is shown for orientation. The best estimate without labels is bold.

- Class matching removes most of the failure on CIFAR-10-C for the three convolutional models. The ANN, which is weak on clean images already, gains less.
- For samples that contain all classes, it changes the error on CIFAR-10-C by at most 0.4 points. Under artificial noise it is worse for ResNet-10 and the CNN, so the usual FID is the safer choice when all classes are present.
- Model confidence is slightly better than class matching for one class with ResNet-18 and the ANN, but it fails for ResNet-10 and the CNN.
- Under strong artificial noise, a single class stays hard to judge: the model then assigns almost everything to a few classes, so the accuracy of one class can be near 0% or near 100%.

```python
estimator = PerformanceEstimator(training_features, training_labels)
estimator.calibrate(noisy_subsets, measured_accuracy, predicted_classes_of_each_subset)
estimator.predict(new_features, predicted_classes)
```

## 2. How FID reacts to 10, 50 or 100 images

| Number of images | 10 | 25 | 50 | 100 | 200 | 500 | 1,000 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| FID of clean images | 243 | 153 | 97 | 66 | 43 | 23 | 14 |
| Error on CIFAR-10-C, calibrated with the same number | 7.3 | 5.0 | 4.6 | 3.9 | 3.7 | 3.4 | 3.7 |
| Error on CIFAR-10-C, calibrated with 1,000 | 30.0 | 17.3 | 11.2 | 5.9 | 3.3 | 2.9 | 3.7 |

FID is too high when there are few images, even on clean data. Below about 200 images the calibration must therefore use subsets of the same size. With this rule, even 10 images give a usable estimate.

![FID by number of images](figures/sample_size.png)

## 3. What the calibration needs

| Labelled calibration images | 200 | 500 | 1,000 | 2,000 | 5,000 |
|:--|--:|--:|--:|--:|--:|
| Error, artificial noise | 5.6 | 4.8 | 4.6 | 4.5 | 4.3 |
| Error, CIFAR-10-C | 4.3 | 4.0 | 3.7 | 4.5 | 3.8 |

| Training images used as reference | 500 | 1,000 | 2,000 | 5,000 | 10,000 |
|:--|--:|--:|--:|--:|--:|
| Error, artificial noise | 4.2 | 4.2 | 4.5 | 4.4 | 4.3 |
| Error, CIFAR-10-C | 4.4 | 4.1 | 4.4 | 3.9 | 3.9 |

| Noise types in the calibration | 1 | 2 | 3 | 4 |
|:--|--:|--:|--:|--:|
| Error, CIFAR-10-C | 4.0 | 4.0 | 4.0 | 3.9 |

![What the calibration needs](figures/calibration_needs.png)

## 4. Which parts of the method matter

| Distance | ResNet-18 | ResNet-10 | CNN | ANN | Average |
|:--|--:|--:|--:|--:|--:|
| Full FID | 4.1 | 3.0 | 4.7 | 2.4 | 3.5 |
| Centre term only | 5.1 | 3.4 | 4.2 | 3.6 | 4.1 |
| Spread term only | 2.5 | 3.8 | 5.6 | 2.4 | 3.6 |
| Full FID, ordinary covariance | 4.5 | 3.1 | 4.3 | 2.9 | 3.7 |

*Average of the errors on artificial noise and CIFAR-10-C.* Full FID is the most accurate on average. The spread term alone is almost as good and is the better choice for ResNet-18, but not for ResNet-10 and the CNN.

For ResNet-18, the kind of curve matters more. FID keeps growing under strong noise while the accuracy stops falling, and a straight line cannot follow that.

| Curve | Error, artificial noise | Error, CIFAR-10-C |
|:--|--:|--:|
| falling curve, isotonic (used) | 4.3 | 3.9 |
| straight line | 21.8 | 12.7 |
| straight line in logit space | 12.0 | 9.7 |

## 5. Intrinsic dimension with more images

| Error on CIFAR-10-C by number of images | 50 | 100 | 500 | 1,000 |
|:--|--:|--:|--:|--:|
| FID | 5.1 | 3.8 | 3.7 | 3.6 |
| PCA spectrum | 16.0 | 9.8 | 11.0 | 8.6 |
| 2NN | 26.9 | 25.4 | 25.7 | 26.4 |

![Intrinsic dimension by number of images](figures/intrinsic_dimension.png)

## 6. A case where the estimate does not hold: realistic corruptions of faces

The age model (ResNet-18-like) was calibrated on artificial noise and tested on blur, compression, brightness and contrast, 100 images per estimate. These numbers are on a different scale from the artificial-noise results and are kept apart from them.

| Corruption | Mean actual MSE | Average error of the FID estimate |
|:--|--:|--:|
| Brightness | 88 | 65 |
| Contrast | 405 | 372 |
| Gaussian blur | 93 | 56 |
| JPEG compression | 25 | 10 |
| Pixelate | 15 | 4 |

The estimate is close for JPEG compression and pixelation and fails for contrast: low-contrast faces land where many training faces already lie, so the distance stays small although the error is large.

![Realistic corruptions of faces](figures/age_realistic_corruptions.png)
