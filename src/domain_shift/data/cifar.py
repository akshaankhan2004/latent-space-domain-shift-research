"""CIFAR-10 normalization values."""

# Printed by the original notebooks and used to train every CIFAR-10 checkpoint.
# The standard deviation is the average of the per-image values, which is smaller
# than the usual pixel-wise one (0.247, 0.243, 0.262); the models need this one.
CIFAR10_MEAN = (0.4913996160030365, 0.48215845227241516, 0.4465307891368866)
CIFAR10_STD = (0.20230092108249664, 0.19941279292106628, 0.20096160471439362)
