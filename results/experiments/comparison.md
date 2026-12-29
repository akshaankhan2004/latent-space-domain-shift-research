| Method | Gaussian classification MAE (%) | Uniform classification MAE (%) | Salt-and-pepper classification MAE (%) | Speckle classification MAE (%) | Regression MSE MAE |
|---|---:|---:|---:|---:|---:|
| fid | 3.18 | 4.99 | 7.52 | 4.43 | 52.51 |
| wasserstein | 4.77 | 5.84 | 2.96 | 9.23 | N/A |
| mmd | 20.08 | 23.55 | 7.04 | 21.36 | N/A |
| twonn | 19.66 | 47.39 | 18.84 | 30.13 | N/A |
| phdim | 43.59 | 17.64 | 12.20 | 25.36 | N/A |
| pca_spectrum | 7.31 | 7.88 | 11.59 | 22.48 | N/A |

Classification MAE is held out on alternating noise levels. Regression is marked N/A until latent feature exports are provided for the regression dataset.
