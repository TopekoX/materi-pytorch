# Model 101 Kelas

## Learning objectives

- Membuat EffNetB2 dengan 101 keluaran.
- Menambahkan data augmentation untuk data training.

## Model

Karena `create_effnetb2_model` menerima `num_classes`, cukup ubah satu argumen:

```python
effnetb2_food101, effnetb2_transforms = create_effnetb2_model(num_classes=101)
```

```python
summary(effnetb2_food101,
        input_size=(1, 3, 224, 224),
        col_names=["input_size", "output_size", "num_params", "trainable"],
        col_width=20,
        row_settings=["var_names"])
```

| | 3 kelas | 101 kelas |
|---|---|---|
| Parameter bisa dilatih | 4.227 | 142.309 |
| Total parameter | 7.705.221 | 7.843.303 |

Hanya lapisan terakhir yang membesar (1408 × 101 bobot + 101 bias), sehingga totalnya cuma bertambah sekitar seratus ribu lebih.

## Data augmentation

Data yang jauh lebih banyak dan kelas yang banyak menambah risiko **overfitting**.

!!! info "Istilah: overfitting dan regularization"
    **Overfitting**: model terlalu hafal data training sehingga kurang baik pada data baru (cirinya loss training jauh lebih rendah daripada loss test).
    **Regularization**: teknik untuk mencegahnya, misalnya menambah data, menyederhanakan model, atau data augmentation.

Tim torchvision memakai berbagai teknik untuk melatih model mereka (TrivialAugment, label smoothing, mixup, cutmix, weight decay, training lebih lama, dan lain-lain). Kita pinjam yang paling mudah: **TrivialAugmentWide**.

```python
food101_train_transforms = torchvision.transforms.Compose([
    torchvision.transforms.TrivialAugmentWide(),
    effnetb2_transforms,
])

print(f"Training transforms:\n{food101_train_transforms}\n")
print(f"Testing transforms:\n{effnetb2_transforms}")
```

- `Compose` menjalankan transform secara berurutan: augmentasi dulu, lalu transform EffNetB2.
- **Data test tidak di-augmentasi**, karena ia mewakili data dunia nyata yang apa adanya.

Augmentasi membuat gambar training lebih beragam sehingga lebih sulit dihafal.

## Ringkasan

- Ganti `num_classes=101`.
- Augmentasi hanya untuk data training.
