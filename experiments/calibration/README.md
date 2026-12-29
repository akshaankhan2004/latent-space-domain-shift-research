# From FID to Accuracy

**Question.** Is there one relation between FID and accuracy that holds for different corruptions?

**Setup.** Model: ResNet-10. 800 subsets of 500 CIFAR-10 test images each: 4 artificial noises at 200 levels. For every subset, the FID and the actual accuracy are measured, and one curve is fitted:

```text
logit(accuracy) = 1.103 − 0.0154 · FID
```

The curve is then applied to 95 subsets of CIFAR-10-C (19 corruptions at 5 severities), which were not used for the fit.

**Result.** The curve explains 95% of the variation on the noisy subsets (R² = 0.95). On CIFAR-10-C its average error is **3.4 accuracy points**.

![Fitted curve and test on CIFAR-10-C](figures/calibration_and_test.png)

Data: [`subsets.csv`](data/subsets.csv), [`summary.json`](data/summary.json).
