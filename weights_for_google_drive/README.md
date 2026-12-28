# Model weights for Google Drive

Public download folder: [Google Drive model weights](https://drive.google.com/drive/folders/1uyo9pKfZ4564fBdfSgCNUIb_l91LMmJI?usp=sharing)

Upload this entire folder to a public Google Drive folder. Set sharing to
**Anyone with the link — Viewer**.

The current Docker platform needs this file first:

```text
Resnet18_CIFAR10_88.88%.pth
```

After downloading it, place it at:

```text
checkpoints/Resnet18_CIFAR10_88.88%.pth
```

The other files are included for the classification and regression experiments
already present in the repository. The duplicate copy under
`Classification/weights/best_weights/` was intentionally excluded.

## Checksums

Verify downloads with `shasum -a 256 <filename>`:

| File | SHA-256 |
|---|---|
| `ANNClassifier_best.pth` | `87ed717bef418a78bda1bad99062e3f3a4648aa85591772ca4f9ac822ee30c24` |
| `CNNClassifier_best.pth` | `47b505f064457cca27791289d4bb5d5ec2ea08b9e3b1292e609ef8a906d648a2` |
| `Resnet18_CIFAR10_88.88%.pth` | `fdfa34de90a56cf5735d92b0903f7f01ed254f141ebb46caf86ed561c737474d` |
| `Resnet18_CIFAR10_FID_REG_74.95%.pth` | `f722b6bc85dfa5147de794a8edb6c90138cf32032d262fe8d78a581d66128ee6` |
| `age_regressor_resnet_10_like.pth` | `807985ab61c859b0bd2e810ea6a9dc78a52606d73483e55b39c1ba4540557e3a` |
| `age_regressor_resnet_18_like.pth` | `5d8fa855340ea9c323b8ba21efcf015f30e62a4e96cac35b62e3021ac04d9892` |
| `ann_weights.pth` | `68ef0def50fef151e67ed44e9669da471e4e6b862a0fe587dde74eda9448bc18` |
| `cnn_weights.pth` | `474b1de575caca89c78390757245a1677078ae4d4a7d66310782ca1a9257b67f` |
| `resnet10_weights.pth` | `5fbaede2422635be8761913e77c1952906a37851aa4dea71cd70deeed19e7b0b` |
