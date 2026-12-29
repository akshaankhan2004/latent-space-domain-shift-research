# Experiments

Every folder has the same layout: a short explanation in `README.md`, the plots in `figures/` and the numbers behind them in `data/`.

| Folder | Question | Main result |
|:--|:--|:--|
| [`calibration`](calibration/README.md) | How does accuracy depend on FID? | One curve, fitted on 800 noisy subsets, predicts accuracy on CIFAR-10-C within 3.4 points |
| [`classification`](classification/README.md) | Can 100 unlabelled images reveal the accuracy of a classifier? | Average error of 2.0 to 5.5 points on CIFAR-10-C for four models |
| [`regression`](regression/README.md) | Does the same method work for a regression model? | Average error of 6% of the mean MSE under artificial noise |
| [`further_experiments`](further_experiments/README.md) | What if there are only 50 images, or images from one class? | Class-matched FID cuts the one-class error from 34 to 9 points |

Run everything with `python scripts/run_experiments.py`, or one part with `--task calibration`, `classification`, `regression` or `further`.
