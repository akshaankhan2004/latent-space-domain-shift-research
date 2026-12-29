# Classification: CIFAR-10 and CIFAR-10-C

**Question.** Can 100 unlabelled images reveal how accurate a classifier is on a new domain?

**Setup.** Four classifiers trained on 50,000 CIFAR-10 images. The reference is 10,000 training images. The calibration uses 5,000 test images with artificial noise at 20 levels; the estimates are tested on the other 5,000. Every condition is tested with 10 subsets of 100 images. A noise type that is tested is left out of the calibration, and CIFAR-10-C is never used for it.

| Model | Clean accuracy | Rank correlation of FID and accuracy, CIFAR-10-C | Error, artificial noise | Error, CIFAR-10-C |
|:--|--:|--:|--:|--:|
| ResNet-18 | 88.9% | −0.96 | 4.1 | 3.9 |
| ResNet-10 | 79.8% | −0.95 | 2.9 | 3.1 |
| CNN | 79.3% | −0.86 | 3.6 | 5.5 |
| ANN | 48.0% | −0.70 | 2.8 | 2.0 |

*Errors are average gaps between the estimated and the actual accuracy, in points.*

![FID against accuracy](figures/fid_vs_performance.png)

![Error by number of images](figures/error_by_number_of_images.png)

## Comparison of methods

| Model and data | FID | KNN distance | Confidence | PCA spectrum | 2NN | PHDim | Magnitude Dim. |
|:--|--:|--:|--:|--:|--:|--:|--:|
| ResNet-18, artificial noise | **4.1** | 4.3 | 7.5 | 14.5 | 21.6 | 19.0 | 21.0 |
| ResNet-18, CIFAR-10-C | **3.9** | 8.6 | 8.0 | 11.1 | 28.2 | 26.9 | 22.4 |
| ResNet-10, artificial noise | **2.9** | 8.7 | 23.3 | 7.0 | 9.4 | 9.5 | 25.5 |
| ResNet-10, CIFAR-10-C | **3.1** | 10.2 | 23.4 | 13.2 | 12.4 | 13.9 | 25.1 |
| CNN, artificial noise | **3.6** | 19.8 | 8.8 | 5.6 | 19.7 | 20.8 | 19.2 |
| CNN, CIFAR-10-C | **5.5** | 19.2 | 21.2 | 7.1 | 22.9 | 23.8 | 21.7 |
| ANN, artificial noise | **2.8** | 5.5 | 5.5 | 3.0 | 3.3 | 5.9 | 6.0 |
| ANN, CIFAR-10-C | **2.0** | 3.1 | 2.5 | 2.3 | 2.5 | 4.1 | 4.3 |

Every corruption separately: [`comparison.md`](data/comparison.md).

## ResNet-18

![Latent space](figures/resnet-18_latent_space.png)
![Artificial noise](figures/resnet-18_artificial_noise.png)
![CIFAR-10-C](figures/resnet-18_cifar10c.png)

## ResNet-10

![Latent space](figures/resnet-10_latent_space.png)
![Artificial noise](figures/resnet-10_artificial_noise.png)
![CIFAR-10-C](figures/resnet-10_cifar10c.png)

## CNN

![Latent space](figures/cnn_latent_space.png)
![Artificial noise](figures/cnn_artificial_noise.png)
![CIFAR-10-C](figures/cnn_cifar10c.png)

## ANN

The ANN is less accurate, but noise hardly changes its features: most corrupted images stay among the training images, and both FID and accuracy move little. Fog and low contrast are the exceptions.

![Latent space](figures/ann_latent_space.png)
![Artificial noise](figures/ann_artificial_noise.png)
![CIFAR-10-C](figures/ann_cifar10c.png)
