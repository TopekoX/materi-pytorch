# Fungsi EffNetB2

## Learning objectives

- Membungkus pembuatan model menjadi fungsi.
- Memahami perbedaan feature extraction dan fine-tuning.

## Mengapa dibuat fungsi?

Kita akan membuat model ini berkali-kali: saat eksperimen, di dalam aplikasi, dan nanti untuk 101 kelas. Dengan fungsi, semua langkah cukup dipanggil satu baris.

```python
def create_effnetb2_model(num_classes:int=3,
                          seed:int=42):
    """Creates an EfficientNetB2 feature extractor model and transforms.

    Args:
        num_classes (int, optional): number of classes in the classifier head.
            Defaults to 3.
        seed (int, optional): random seed value. Defaults to 42.

    Returns:
        model (torch.nn.Module): EffNetB2 feature extractor model.
        transforms (torchvision.transforms): EffNetB2 image transforms.
    """
    # Weights, transform, dan model pre-trained
    weights = torchvision.models.EfficientNet_B2_Weights.DEFAULT
    transforms = weights.transforms()
    model = torchvision.models.efficientnet_b2(weights=weights)

    # Bekukan semua lapisan dasar
    for param in model.parameters():
        param.requires_grad = False

    # Ganti classifier, dengan seed agar bisa diulang
    torch.manual_seed(seed)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features=1408, out_features=num_classes),
    )

    return model, transforms
```

- `num_classes` menentukan jumlah keluaran; bawaannya 3.
- `seed` membuat bobot awal head selalu sama, agar hasilnya mudah diulang.
- Fungsi mengembalikan **dua** hal: model dan transformnya.

## Memakai fungsi

```python
effnetb2, effnetb2_transforms = create_effnetb2_model(num_classes=3,
                                                      seed=42)
```

`effnetb2_transforms` bisa dicetak untuk melihat isinya: ukuran resize, ukuran crop, mean, dan standar deviasi.

## Feature extraction atau fine-tuning?

| | Feature extraction | Fine-tuning |
|---|---|---|
| Lapisan dasar | Dibekukan semua | Sebagian atau seluruhnya ikut dilatih |
| Yang dilatih | Hanya head | Head dan sebagian lapisan dasar |
| Biasanya cocok | Data sedikit | Data jauh lebih banyak |

## Ringkasan

- `create_effnetb2_model` mengembalikan model dan transform.
- Fungsi ini akan dipakai lagi di aplikasi dan untuk FoodVision Big.
