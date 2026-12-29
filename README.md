# Estimating Model Performance under Domain Shift from Latent-Space Geometry

Research under the guidance of **Prof. Abhirup Ghosh, University of Birmingham**.

A trained model meets images from a new domain. Nobody has labelled them, and there are only a few. **How accurate will the model be on them?**

This project answers that question by measuring how far the new images lie from the training data in the model's latent space. The model is not retrained and the new images need no labels. From only **100 unlabelled images**:

| Task | Result on corruptions that the method never saw during calibration |
|:--|:--|
| Classification (CIFAR-10-C, ResNet-18) | accuracy estimated within **3.9 points** on average, where the actual accuracy ranges from 20% to 88% |
| Regression (age from faces, artificial noise) | the estimate misses the mean squared error (MSE) by only **6%** on average, R² = 0.99 |
| Samples with images from **one class only** | usual FID misses by 34 points; a variation on it, **class-matched FID**, misses by **9** |

![Estimated and actual accuracy for the 19 CIFAR-10-C corruptions](experiments/classification/figures/resnet-18_cifar10c.png)

📄 The full write-up is in the [research report](report/main.pdf). All experiments, plots and data are in [`experiments/`](experiments/README.md).

---

## 1. The Problem

A model is trained on a large dataset and then deployed. The images it receives there can be different: a noisier sensor, fog, blur, stronger compression. This is **domain shift**. Accuracy drops, and nothing warns us, because the new images have no labels to check against.

Collecting and labelling a large test set for every new domain is slow and expensive. Often only a handful of images exists. So the core of the problem is the small number of images:

> **Can the distance between a few new images and the training data, measured in latent space, tell us how well the model will perform on the new domain?**

---

## 2. Data

| | Classification | Regression |
|:--|:--|:--|
| Dataset | CIFAR-10: 10 classes, 32 × 32 pixels | UTKFace: age prediction, 224 × 224 pixels |
| **Images the models were trained on** | **50,000** (5,000 per class) | **30,736** |
| Training images used as the reference | 10,000 | 2,000 |
| Labelled images for calibration | 5,000 | 1,000 |
| Images for testing the estimates | another 5,000 | another 1,000 |
| **Images behind each estimate** | **100**, unlabelled | **100**, unlabelled |
| Test subsets per model | 800 with artificial noise, 950 from CIFAR-10-C | 800 with artificial noise |
| Models | ResNet-18, ResNet-10, CNN, ANN | ResNet-18-like, ResNet-10-like |

**Artificial noise** (Gaussian, uniform, salt-and-pepper, speckle) is added at 20 levels. It is used to learn the relation between distance and performance. **CIFAR-10-C** is a public benchmark with 19 realistic corruptions at 5 severities: noise, blur, weather and digital effects. It is used only for testing.

---

## 3. Method

1. **Reference.** Pass training images through the model and keep the output of the layer before the prediction. These are the latent features.
2. **Distance.** Do the same for a few new images and measure how far they lie from the training features.
3. **Calibration.** Add artificial noise to labelled images of the original domain, take many small subsets, and learn how accuracy falls as the distance grows.
4. **Estimate.** For a new domain, measure the distance of its few unlabelled images and read the expected accuracy from the curve.

A noise type that is being tested is always left out of the calibration, and CIFAR-10-C is never used for calibration.

---

## 4. What Was Tried: from Intrinsic Dimension to FID

The first idea was that corruption changes the **intrinsic dimension** of the latent space, meaning the number of directions in which the features really vary. Four such measures were tested. They do react to corruption, but not in the same way every time: with ResNet-18, strong Gaussian noise raises the 2NN dimension from 15.6 to 17.7 and a strong loss of contrast lowers it to 8.5, although both leave an accuracy of 20%. So dimension alone does not give a reliable estimate. Measuring the **distance to the training data** worked much better, and FID worked best.

| Step | Method | What it measures | Average error (points) |
|:--|:--|:--|--:|
| 1. Intrinsic dimension | PCA spectrum | directions needed to keep 90% of the variance | 8.0 |
| 1. Intrinsic dimension | 2NN | intrinsic dimension from the two nearest neighbours | 15.0 |
| 1. Intrinsic dimension | PHDim | intrinsic dimension from persistent homology | 15.5 |
| 1. Intrinsic dimension | Magnitude Dimension | how the effective number of points grows with scale | 18.1 |
| 2. Distance to the training data | KNN distance | average distance to the 100 nearest training images | 9.9 |
| 2. Distance to the training data | **FID** | difference in centre and spread from the training data | **3.5** |
| Baseline | Model confidence | the model's average top probability | 12.5 |

*Average over four classifiers, artificial noise and CIFAR-10-C, 100 images per estimate. Lower is better.*

2NN was the best of the three nonlinear dimension estimators, and the PCA spectrum was the best dimension measure overall. More images do not close the gap: with 1,000 images, 2NN still misses by 26 points on CIFAR-10-C with ResNet-18, and FID by 4.

![Error of intrinsic dimension and FID by number of images](experiments/further_experiments/figures/intrinsic_dimension.png)

---

## 5. Why Distance in Latent Space Works

Each grey island is one class of the training data. The coloured points are 100 new images: blue if the model classifies them correctly, orange if not.

![t-SNE map of the ResNet-18 latent space for clean, noisy and CIFAR-10-C images](experiments/classification/figures/resnet-18_latent_space.png)

Clean images land on the islands of the training data. As corruption grows, the images leave the islands and collapse into one small region, and accuracy falls with them. The same happens in the full latent space with its 512 dimensions: for clean images, 95% of the 10 nearest neighbours are training images; under the strongest noise, 0%.

This map was made with t-SNE, which shows who is close to whom, but not how far apart the islands are. The shift itself is therefore measured in the full latent space. **FID** (Fréchet Inception Distance) captures both the move and the collapse:

```text
FID  =  ‖ μ_train − μ_new ‖²   +   Tr( Σ_train + Σ_new − 2 (Σ_train · Σ_new)^½ )
        how far the centre moved    how much the spread and shape changed

estimated accuracy  =  f( FID )     f is a falling curve learned from artificial noise
```

Here μ is the mean and Σ the covariance of the latent features. With few images the covariance is unreliable, so a Ledoit-Wolf estimate is used.

---

## 6. Results

### Classification

Each dot is a separate subset of 100 images. The larger its FID, the lower its accuracy.

![FID against accuracy for four classifiers](experiments/classification/figures/fid_vs_performance.png)

The estimate follows the actual accuracy as noise increases, although the noise in each panel was left out of the calibration. The figure at the top of this page shows the same for CIFAR-10-C.

![Estimated and actual accuracy under artificial noise](experiments/classification/figures/resnet-18_artificial_noise.png)

| Model | Accuracy on clean images | Error, artificial noise | Error, CIFAR-10-C | CIFAR-10-C error if no drop is assumed |
|:--|--:|--:|--:|--:|
| ResNet-18 | 88.9% | **4.1** | **3.9** | 17.3 |
| ResNet-10 | 79.8% | **2.9** | **3.1** | 18.1 |
| CNN | 79.3% | **3.6** | **5.5** | 15.2 |
| ANN | 48.0% | **2.8** | **2.0** | 2.6 |

*Errors are average gaps in accuracy points.*

### Regression

The same method estimates the error of a model that predicts age from a face. Here the training faces form a line from young to old. Clean faces lie along the whole line. Noise pushes them towards the old end, so the model takes them for older people: under the strongest Gaussian noise, the mean estimated age of the 100 faces shown rises from 33 to 77 years, although their true mean age is 34.

![t-SNE map of the latent space of the age model](experiments/regression/figures/resnet-18-like_latent_space.png)

Again, distance and error grow together:

![FID against MSE for two age models](experiments/regression/figures/fid_vs_performance.png)

![Estimated and actual MSE under artificial noise](experiments/regression/figures/resnet-18-like_artificial_noise.png)

The average miss is 72 for an average MSE of 1,267. The method needs a reasonably good model: for the ResNet-10-like network, which has only 11,649 parameters, it misses by 68%.

---

## 7. Very Few Images, and Images from Few Classes

**How few images are enough?** About 100 for most models. Average error of the estimate:

| Number of unlabelled images | 25 | 50 | 100 | 200 | 500 | 1,000 |
|:--|--:|--:|--:|--:|--:|--:|
| ResNet-18, CIFAR-10-C (points) | 5.3 | 4.3 | 3.9 | 3.7 | 3.8 | 3.7 |
| ResNet-10, CIFAR-10-C (points) | 5.4 | 4.0 | 3.1 | 2.8 | 2.5 | 2.5 |
| CNN, CIFAR-10-C (points) | 7.7 | 7.0 | 5.5 | 4.7 | 4.2 | 3.9 |
| ANN, CIFAR-10-C (points) | 2.8 | 2.0 | 2.0 | 2.0 | 2.1 | 2.2 |
| Age model, artificial noise (% of the mean MSE) | 9% | 8% | 6% | 5% | 4% | 4% |

FID itself rises when there are fewer images: clean data scores 14 with 1,000 images and 243 with 10. Small samples therefore need a calibration with subsets of the same size. With this rule, even 10 images give an average error of 7.3 points on CIFAR-10-C. With a curve learned from 1,000-image subsets, the error is 30 points.

**What if the few images come from only one or two classes?** The usual FID fails. It takes the missing classes for a shift: 100 *clean* images of cars have an FID of 419, against 67 for clean images of all classes.

So we tried a variation on FID that compares like with like. The model's own predictions show which classes are present, and the training data is re-weighted to the same mix before measuring the distance. We call it **class-matched FID**, and it worked: with 100 images of one class, the error falls from 34 to 9 points. The new images still need no labels.

![Error by number of classes in the sample](experiments/further_experiments/figures/class_balance.png)

| Classes in the sample | FID, 50 images | Class-matched FID, 50 images | FID, 100 images | Class-matched FID, 100 images |
|:--|--:|--:|--:|--:|
| 1 | 34.5 | **9.3** | 33.6 | **9.3** |
| 2 | 23.8 | **7.5** | 23.5 | **7.0** |
| 5 | 7.8 | **5.3** | 8.0 | **4.8** |
| 10 (all) | 4.2 | **4.0** | 4.1 | **3.8** |

*ResNet-18 on CIFAR-10-C, average error in accuracy points.*

Class matching helps all four classifiers. With one class, the model's own confidence is slightly better for ResNet-18 (8.4 points against 9.3), but it fails for ResNet-10 (31 against 12) and the CNN (26 against 13). Strong artificial noise on a single class remains difficult.

**What if no class is missing, but one is much more common?** Class matching helps here too. When one class makes up half of the images, it lowers the average error of the four classifiers from 11.4 to 6.6 points with 100 images, and from 13.4 to 10.5 with 10. For a random mix of all classes it brings no gain, so the usual FID is the better choice there.

**Why does class matching work?** The [Class-Matched FID Proof (PDF)](class_matched_fid_proof/class_matched_fid_proof.pdf) explains the results of this section. The usual FID measures two things at once, the different class mix and the corruption. Class matching removes the class mix. If the class shares are known, this is exact for clean images and for a corruption that moves all classes equally.

| Result of the proof | Where it shows up in the experiments |
|:--|:--|
| The class mix alone raises the usual FID, even for clean images | 100 clean images of cars (ResNet-18): FID of 419 instead of 67 |
| Class matching removes this extra distance | One class only (ResNet-18): error of 9 instead of 34 points. One class at 50% (average of four classifiers): 6.6 instead of 11.4 |
| If the classes are mixed as in training, there is almost nothing to remove | Random mix of all classes: no gain |
| It is not better for every corruption: if the classes can no longer be told apart, the usual FID is closer | Strong noise on a single class remains difficult |

**Is there another way?** The [dispersion score](experiments/further_experiments/README.md#3-another-approach-the-dispersion-score) of Xie et al. (2023) needs no training data and measures how far apart the predicted classes lie. On the same images it comes close for a random mix (4.8 points against 3.6 for class-matched FID). It misses by 11.9 points when one class makes up half of the images, and by 37 when only one class is present.

More in [further experiments](experiments/further_experiments/README.md): 200 labelled calibration images are almost as good as 5,000 (4.3 against 3.8 points), and one noise type already gives 4.0 points.

---

## 8. Comparison by Corruption Type

ResNet-18, 100 images per estimate, average error in accuracy points. The best value in each row is bold.

| Corruption | FID | KNN distance | Confidence | PCA spectrum | 2NN | PHDim | Magnitude Dim. |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Gaussian noise | **2.0** | 2.5 | 7.0 | 9.2 | 22.8 | 18.2 | 16.6 |
| Uniform noise | **3.5** | 3.6 | 7.8 | 15.3 | 23.0 | 20.2 | 21.0 |
| Salt-and-pepper noise | **4.7** | 5.4 | 8.1 | 16.3 | 21.6 | 21.7 | 29.4 |
| Speckle noise | 6.4 | **5.8** | 7.0 | 17.0 | 19.2 | 16.1 | 16.9 |
| CIFAR-10-C noise (4 types) | **4.2** | 7.0 | 10.1 | 12.4 | 16.4 | 16.6 | 14.7 |
| CIFAR-10-C blur (5 types) | **4.4** | 12.1 | 8.8 | 8.0 | 27.7 | 28.9 | 19.5 |
| CIFAR-10-C weather (5 types) | **3.7** | 6.1 | 6.4 | 11.2 | 31.9 | 27.8 | 29.2 |
| CIFAR-10-C digital (5 types) | **3.2** | 8.9 | 7.2 | 12.9 | 34.5 | 32.4 | 24.7 |
| **All artificial noise** | **4.1** | 4.3 | 7.5 | 14.5 | 21.6 | 19.0 | 21.0 |
| **All CIFAR-10-C** | **3.9** | 8.6 | 8.0 | 11.1 | 28.2 | 26.9 | 22.4 |

Age model (ResNet-18-like), average error in MSE:

| Noise | Mean actual MSE | FID | KNN distance | Magnitude Dim. | 2NN | PHDim | PCA spectrum |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Gaussian | 1,356 | **54** | 71 | 410 | 475 | 708 | 793 |
| Uniform | 818 | **50** | 79 | 460 | 514 | 660 | 749 |
| Salt-and-pepper | 1,946 | **128** | 154 | 489 | 729 | 1,047 | 1,097 |
| Speckle | 948 | **56** | 106 | 485 | 518 | 565 | 556 |
| **All artificial noise** | 1,267 | **72** | 103 | 461 | 559 | 745 | 799 |

Tables for every model and all 19 corruptions: [classification](experiments/classification/data/comparison.md), [regression](experiments/regression/data/comparison.md).

---

## 9. Limitations

- Calibration needs labelled images from the **original** domain once for each model. The new domain needs none.
- The new domains tested here are corrupted versions of the original images. New object types were not tested.
- For regression, the estimate holds for artificial noise. It did not hold for every realistic corruption: for low-contrast faces the error stayed hidden. The report covers this separately.
- The age models were trained on almost all of UTKFace, so the test faces were very likely seen in clean form during training.

---

## 10. Repository

```text
experiments/              every experiment with its plots, data and a short explanation
report/                   the research report (PDF and LaTeX)
class_matched_fid_proof/  why class-matched FID works: problem statement and proof (PDF)
src/domain_shift/         data, models, metrics, estimator, experiments, plots
scripts/                  run_experiments.py runs everything, download_data.py only downloads
tests/                    automated checks
```

| Data and weights | Source |
|:--|:--|
| CIFAR-10 | [University of Toronto](https://www.cs.toronto.edu/~kriz/cifar.html) |
| CIFAR-10-C | [Zenodo](https://zenodo.org/records/2535967) |
| UTKFace | [Kaggle](https://www.kaggle.com/datasets/jangedoo/utkface-new) |
| Trained weights | [Google Drive](https://drive.google.com/drive/folders/1uyo9pKfZ4564fBdfSgCNUIb_l91LMmJI?usp=sharing) |

**Use it on your own model:**

```python
from domain_shift.estimation import PerformanceEstimator

estimator = PerformanceEstimator(training_features)          # latent features, one row per image
estimator.calibrate(noisy_subsets, measured_accuracy)        # small labelled subsets with artificial noise
estimator.predict(new_features)                              # a few unlabelled images
```

**Install without Docker** (Python 3.11 or newer, from the folder of the cloned repository):

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[test]"
python scripts/run_experiments.py
```

**References.** CIFAR-10 (Krizhevsky, 2009); CIFAR-10-C (Hendrycks and Dietterich, ICLR 2019); UTKFace (Zhang et al., CVPR 2017); FID (Heusel et al., NeurIPS 2017). Deng and Zheng (CVPR 2021) relate Fréchet distance to classifier accuracy for test sets with the same classes as the training data. This project goes further to very small samples, samples with few classes, regression, and a comparison with intrinsic dimension. Matching class proportions is an established idea, used before with another distance (MMD) for domain adaptation (Yan et al., CVPR 2017) and for identifying dataset shift (Roschewitz et al., 2024); here it is tried as a variation on FID to estimate accuracy. The dispersion score is by Xie et al. (NeurIPS 2023).

---

## 11. Install and Run with Docker

Install [Docker](https://docs.docker.com/get-started/get-docker/) and [Git](https://git-scm.com/downloads), then run these commands in a terminal (macOS, Linux or Windows PowerShell).

**1. Install the full repository:**

```bash
git clone https://github.com/akshaankhan2004/latent-space-domain-shift-research.git
cd latent-space-domain-shift-research
docker build -t domain-shift-research .
```

**2. Check the installation with a small run.** The first run also downloads the datasets and the trained weights (about 3.5 GB). After that, the check takes 4 to 6 minutes on an Apple M1 Pro.

```bash
docker run --rm --init -v "$PWD/data:/workspace/data" -v "$PWD/weights:/workspace/weights" -v "$PWD/experiments:/workspace/experiments" domain-shift-research --quick --task classification --models ResNet-18
```

**3. Run every experiment.** The results and plots are written to `experiments/`. On a CPU this takes several hours.

```bash
docker run --rm --init -v "$PWD/data:/workspace/data" -v "$PWD/weights:/workspace/weights" -v "$PWD/experiments:/workspace/experiments" domain-shift-research
```

With an NVIDIA GPU ([Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) needed):

```bash
docker run --rm --init --gpus all -v "$PWD/data:/workspace/data" -v "$PWD/weights:/workspace/weights" -v "$PWD/experiments:/workspace/experiments" domain-shift-research
```

**Other useful commands**

Only download the datasets and weights:

```bash
docker run --rm --init --entrypoint python -v "$PWD/data:/workspace/data" -v "$PWD/weights:/workspace/weights" domain-shift-research scripts/download_data.py
```

Run the automated checks:

```bash
docker run --rm --init --entrypoint python domain-shift-research -m pytest -q
```
