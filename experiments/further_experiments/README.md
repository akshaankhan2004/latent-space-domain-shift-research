# Further Experiments

All experiments use CIFAR-10 and CIFAR-10-C, small unlabelled samples, and corruptions that were not used in the calibration. Errors are average gaps in accuracy points. Unless stated otherwise, the model is ResNet-18 and an estimate uses 100 images.

## 1. Images from only one or two classes

A sample of 50 or 100 images from one class is small **and** biased. The usual FID fails here, because it compares one class with training data of all ten. Clean car images already look like a strong shift. They lie where the training images of cars lie, but far from the average of all ten classes:

![One class in latent space](figures/one_class_latent_space.png)

So we tried a variation on FID that compares like with like. **Class-matched FID** takes the classes that the model itself predicts for the new images, mixes the per-class training statistics in the same proportions, and measures the distance to that mix. The new images need no labels, and the calibration is the usual one with all classes. It worked: for one class and ResNet-18, the error on CIFAR-10-C falls from 33.6 to 9.3 points.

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

## 2. Samples with uneven classes

Often no class is missing, but one is much more common than the others. Here one class makes up 30%, 50% or 70% of the images, and the rest come from the other nine. The calibration still uses a random mix.

![Error for random and uneven samples](figures/uneven_classes.png)

| Classes in the sample | Method | 5 images | 10 images | 25 images | 50 images | 100 images | 200 images | 500 images |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| Random mix of all classes | FID | **9.8** | **7.4** | **5.3** | **4.1** | **3.5** | **3.4** | **3.1** |
|  | Class-matched FID | 10.2 | 8.6 | 6.2 | 4.5 | 3.6 | **3.4** | 3.3 |
| One class is 30% | FID | **10.7** | **8.8** | **7.1** | 6.4 | 5.7 | 6.0 | 5.4 |
|  | Class-matched FID | 10.9 | 9.5 | **7.1** | **5.5** | **4.5** | **4.6** | **4.2** |
| One class is 50% | FID | 13.7 | 13.4 | 12.5 | 11.9 | 11.4 | 11.6 | 11.1 |
|  | Class-matched FID | **11.7** | **10.5** | **8.8** | **7.4** | **6.6** | **6.5** | **6.3** |
| One class is 70% | FID | 18.3 | 20.5 | 20.4 | 20.5 | 18.8 | 18.9 | 18.3 |
|  | Class-matched FID | **13.1** | **12.4** | **10.6** | **9.5** | **9.1** | **8.9** | **9.0** |

*CIFAR-10-C, average error of the four classifiers in accuracy points.*

- With one class at 50%, class matching is clearly better in 25 of 28 combinations of model and number of images, and at 70% in 27 of 28. "Clearly" means that the 95% interval over the 19 corruption types excludes zero.
- At 30%, the average gain starts at about 50 images. With 5 or 10 images, class matching is worse for ResNet-10.
- More images do not repair the usual FID. With one class at 50%, its error stays near 11 points, while class matching falls from 11.7 to 6.3.
- For a random mix, class matching brings no gain on average. It is worse for ResNet-10 with up to 50 images, so the usual FID is the safer choice there.
- For the ANN, model confidence is slightly better than class matching in most uneven samples. For ResNet-18 this happens only with 200 or 500 images. For ResNet-10 and the CNN, confidence fails (more than 20 points of error).

Every model separately: [`uneven_classes.json`](data/uneven_classes.json).

## 3. Another approach: the dispersion score

Xie et al. (NeurIPS 2023) look at the same difficulty from another side. Their **dispersion score** measures how far apart the predicted classes lie in latent space, and it needs no training data. Here it is tested on the same images and with the same kind of calibration. The feature vectors are scaled to unit length, because the score was less accurate without this step (9.6 instead of 4.8 points for a random mix of 100 images).

![FID, class-matched FID and dispersion score](figures/dispersion_score.png)

| Sample of 100 images | FID | Class-matched FID | Dispersion score |
|:--|--:|--:|--:|
| Random mix of all classes | **3.5** | 3.6 | 4.8 |
| One class is 30% | 5.7 | **4.5** | 6.5 |
| One class is 50% | 11.4 | **6.6** | 11.9 |
| One class is 70% | 18.8 | **9.1** | 21.8 |
| Two classes only | 24.3 | **9.4** | 13.2 |
| One class only | 33.4 | **12.8** | 37.3 |

*CIFAR-10-C, average error of the four classifiers in accuracy points.*

- The two approaches suit different samples. For a random mix they are close, and with 500 images the dispersion score is slightly better (3.0 against 3.3 points).
- When one class dominates or most classes are missing, class matching stays closer to the true accuracy. With one class at 50%, it is clearly better in 19 of 28 combinations of model and number of images and clearly worse in none. For a random mix it is clearly better in 10 and clearly worse in 2.
- With a single class there is nothing to separate. The dispersion score is then low even if the model works well, and it underestimates the accuracy by 32 points on average.
- For the ANN, the two differ little unless one class makes up most of the sample.

The score follows the formula of the paper. The authors report how well it correlates with accuracy, while this study turns it into an accuracy estimate with a calibration on artificial noise.

## 4. How FID reacts to 10, 50 or 100 images

| Number of images | 10 | 25 | 50 | 100 | 200 | 500 | 1,000 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| FID of clean images | 243 | 153 | 97 | 66 | 43 | 23 | 14 |
| Error on CIFAR-10-C, calibrated with the same number | 7.3 | 5.0 | 4.6 | 3.9 | 3.7 | 3.4 | 3.7 |
| Error on CIFAR-10-C, calibrated with 1,000 | 30.0 | 17.3 | 11.2 | 5.9 | 3.3 | 2.9 | 3.7 |

FID is too high when there are few images, even on clean data. Below about 200 images the calibration must therefore use subsets of the same size. With this rule, even 10 images give a usable estimate.

![FID by number of images](figures/sample_size.png)

## 5. What the calibration needs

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

## 6. Which parts of the method matter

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

## 7. Intrinsic dimension with more images

| Error on CIFAR-10-C by number of images | 50 | 100 | 500 | 1,000 |
|:--|--:|--:|--:|--:|
| FID | 5.1 | 3.8 | 3.7 | 3.6 |
| PCA spectrum | 16.0 | 9.8 | 11.0 | 8.6 |
| 2NN | 26.9 | 25.4 | 25.7 | 26.4 |

![Intrinsic dimension by number of images](figures/intrinsic_dimension.png)

## 8. A case where the estimate does not hold: realistic corruptions of faces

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
