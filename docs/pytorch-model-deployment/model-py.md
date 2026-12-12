# Skrip model.py

## Learning objectives

- Menyimpan fungsi pembuat model sebagai skrip.

## Mengapa perlu `model.py`?

File `.pth` hanya berisi **bobot**. Untuk memakainya, aplikasi harus membuat **arsitektur** yang sama terlebih dahulu. Itulah tugas `model.py`.

## Menulis file dengan `%%writefile`

`%%writefile` adalah perintah khusus notebook: isi sel **disimpan ke file**, tidak dijalankan. Karena skrip berdiri sendiri, ia harus mengimpor sendiri semua yang dipakainya.

```python
%%writefile demos/foodvision_mini/model.py
import torch
import torchvision

from torch import nn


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
    weights = torchvision.models.EfficientNet_B2_Weights.DEFAULT
    transforms = weights.transforms()
    model = torchvision.models.efficientnet_b2(weights=weights)

    for param in model.parameters():
        param.requires_grad = False

    torch.manual_seed(seed)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features=1408, out_features=num_classes),
    )

    return model, transforms
```

## Menguji skrip

```python
from demos.foodvision_mini import model

effnetb2_model, effnetb2_transforms_import = model.create_effnetb2_model()
```

Hasilnya disimpan dengan nama variabel lain agar tidak menimpa model yang sudah dilatih. Kalau tidak ada error, skripnya bekerja.

## Ringkasan

- `model.py` = arsitektur; `.pth` = bobot. Keduanya dibutuhkan.
