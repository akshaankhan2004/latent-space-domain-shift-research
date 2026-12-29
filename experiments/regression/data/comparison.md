# Mean absolute error of every method (MSE), 100 unlabelled images

## ResNet-18-like

| Corruption | Mean actual | FID | KNN distance | Magnitude Dimension | 2NN | PHDim | PCA spectrum |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Gaussian | 1356 | 54 | 71 | 410 | 475 | 708 | 793 |
| Uniform | 818 | 50 | 79 | 460 | 514 | 660 | 749 |
| Salt-and-pepper | 1946 | 128 | 154 | 489 | 729 | 1047 | 1097 |
| Speckle | 948 | 56 | 106 | 485 | 518 | 565 | 556 |
| **Artificial noise, mean** | 1267 | **72** | **103** | **461** | **559** | **745** | **799** |

## ResNet-10-like

| Corruption | Mean actual | FID | PCA spectrum | KNN distance | PHDim | Magnitude Dimension | 2NN |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Gaussian | 1219 | 553 | 1078 | 753 | 803 | 1183 | 1146 |
| Uniform | 1185 | 328 | 566 | 331 | 888 | 1161 | 1242 |
| Salt-and-pepper | 4954 | 3717 | 3773 | 3749 | 4031 | 4072 | 4131 |
| Speckle | 722 | 914 | 731 | 1594 | 805 | 1513 | 1417 |
| **Artificial noise, mean** | 2020 | **1378** | **1537** | **1607** | **1632** | **1982** | **1984** |
