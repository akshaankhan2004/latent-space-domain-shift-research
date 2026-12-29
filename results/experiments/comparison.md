| Method | Gaussian classification MAE (%) | Uniform classification MAE (%) | Salt-and-pepper classification MAE (%) | Speckle classification MAE (%) |
|---|---:|---:|---:|---:|
| fid | 3.18 | 4.99 | 7.52 | 4.43 |
| wasserstein | 4.77 | 5.84 | 2.96 | 9.23 |
| mmd | 20.08 | 23.55 | 7.04 | 21.36 |
| twonn | 19.66 | 47.39 | 18.84 | 30.13 |
| phdim | 43.59 | 17.64 | 12.20 | 25.36 |
| pca_spectrum | 7.31 | 7.88 | 11.59 | 22.48 |

Classification MAE is held out on alternating noise levels. Regression results are shown separately in the FID experiment folder.
