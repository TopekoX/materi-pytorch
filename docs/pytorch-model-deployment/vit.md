# Model ViT

## Learning objectives

- Membuat feature extractor dari ViT-B/16.
- Membandingkan jumlah parameternya dengan EfficientNet-B2.

## Varian yang dipilih

`torchvision.models` menyediakan beberapa ukuran: ViT-B (*base*), ViT-L (*large*), dan ViT-H (*huge*). Makin besar, hasilnya cenderung lebih baik,
tetapi makin sulit di-deploy: ViT-B punya sekitar 86 juta parameter, sedangkan ViT-H sekitar 633 juta. Kita pakai **ViT-B/16**.

Head pada ViT bernama `heads`, bukan `classifier`:

```python
vit = torchvision.models.vit_b_16()
vit.heads
```

## Fungsi pembuat model

```python
def create_vit_model(num_classes:int=3,
                     seed:int=42):
    """Creates a ViT-B/16 feature extractor model and transforms.

    Args:
        num_classes (int, optional): number of target classes. Defaults to 3.
        seed (int, optional): random seed value for output layer. Defaults to 42.

    Returns:
        model (torch.nn.Module): ViT-B/16 feature extractor model.
        transforms (torchvision.transforms): ViT-B/16 image transforms.
    """
    weights = torchvision.models.ViT_B_16_Weights.DEFAULT
    transforms = weights.transforms()
    model = torchvision.models.vit_b_16(weights=weights)

    # Bekukan semua parameter
    for param in model.parameters():
        param.requires_grad = False

    # Ganti head (bagian ini bisa dilatih)
    torch.manual_seed(seed)
    model.heads = nn.Sequential(nn.Linear(in_features=768,
                                          out_features=num_classes))

    return model, transforms
```

Polanya sama dengan fungsi EffNetB2. Bedanya nama head dan `in_features=768`, yaitu ukuran embedding ViT-B.

```python
vit, vit_transforms = create_vit_model(num_classes=3,
                                       seed=42)
```

## Transform dan ringkasan

Cetak `vit_transforms`. Ukuran gambarnya berbeda dari EffNetB2 (ViT memakai 224 × 224), sedangkan mean dan standar deviasinya sama atau sangat mirip karena keduanya dilatih pada ImageNet.

```python
summary(vit,
        input_size=(1, 3, 224, 224),
        col_names=["input_size", "output_size", "num_params", "trainable"],
        col_width=20,
        row_settings=["var_names"])
```

| | Jumlah parameter |
|---|---|
| Total | 85.800.963 |
| Bisa dilatih | 2.307 |

## Ringkasan

- ViT-B/16 memakai head `heads` dengan masukan 768.
- Total parameternya sekitar 11 kali EffNetB2.
