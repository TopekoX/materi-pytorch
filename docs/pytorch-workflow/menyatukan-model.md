# Menyatukan (2): Model

## Learning objectives

- Membangun model regresi linear dengan layer `nn.Linear`.
- Memahami bahwa layer membuat parameternya sendiri.
- Mengenal nama lain untuk linear layer.

Model sebelumnya membuat `weights` dan `bias` secara manual. Itu bagus untuk belajar, tetapi di praktik
kita biasanya memakai **layer yang sudah ada** di `torch.nn`, dan layer itu yang membuat parameternya.

## Model dengan `nn.Linear`

Datanya linear (garis lurus), jadi kita pakai `nn.Linear`:

```python
class LinearRegressionModelV2(nn.Module):
    def __init__(self):
        super().__init__()
        # Pakai nn.Linear() untuk membuat parameter model
        self.linear_layer = nn.Linear(in_features=1,
                                      out_features=1)

    # Forward: melewatkan data ke linear layer
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_layer(x)

# Atur seed dan buat instance
torch.manual_seed(42)
model_1 = LinearRegressionModelV2()
model_1, model_1.state_dict()
```

Hasilnya:

```text title="Output"
(LinearRegressionModelV2(
   (linear_layer): Linear(in_features=1, out_features=1, bias=True)
 ),
 OrderedDict([('linear_layer.weight', tensor([[0.7645]])),
              ('linear_layer.bias', tensor([0.8300]))]))
```

`state_dict()` berisi `linear_layer.weight` dan `linear_layer.bias` dengan nilai awal acak (seed 42).

### Penjelasan

- `nn.Linear(in_features=1, out_features=1)`: menerima input berukuran 1 dan mengeluarkan output berukuran 1. Itu cocok
  dengan data kita, satu nilai `X` berpasangan dengan satu nilai `y`. Ukuran input dan output bergantung pada data
  yang dipakai, dan akan sering berubah di materi selanjutnya.
- `nn.Linear` menerapkan transformasi linear pada data masuk, yaitu rumus `y = x Aᵀ + b`. Ini sama dengan rumus
  regresi linear yang kita tulis manual sebelumnya (`weight * X + bias`). Huruf-hurufnya boleh berbeda.
- Karena kita subclass `nn.Module`, `forward` tetap harus ditimpa. Di sini isinya sekadar melewatkan `x` ke layer.
- Tanda tipe `x: torch.Tensor` dan `-> torch.Tensor` adalah *type hint* Python, hanya penanda bahwa input dan output
  berupa tensor.

!!! warning "Perhatikan jumlah underscore"
    Jika `state_dict()` kosong, periksa `__init__`. Salah menulis `__init__` (jumlah underscore keliru) membuat
    constructor tidak pernah dijalankan, sehingga layer tidak pernah dibuat.

Nilai awal parameternya berbeda dari model sebelumnya walau seed sama. Itu karena PyTorch membuat layer dengan cara
inisialisasi acak yang berbeda dari `torch.randn`.

### Dibanding model sebelumnya

| Model | Parameter | Forward |
| --- | --- | --- |
| `LinearRegressionModel` | Dibuat manual dengan `nn.Parameter` | Menulis rumus sendiri |
| `LinearRegressionModelV2` | Dibuat otomatis oleh `nn.Linear` | Melewatkan data ke layer |

Gaya V2 inilah yang akan kamu temui di sebagian besar model PyTorch: menumpuk layer siap pakai dari `torch.nn` lalu
memanggilnya di `forward`. `torch.nn` punya banyak layer: konvolusi, pooling, padding, normalisasi, recurrent,
transformer, linear, dropout, dan lainnya. Neural network memang tersusun dari layer-layer transformasi matematika.

### Nama lain linear layer

Layer ini juga disebut *linear transform*, *probing layer*, *fully connected layer*, atau *dense layer* (di
TensorFlow). Semuanya mengimplementasikan transformasi linear yang sama.

## Kode lengkap

Berikut kode dari awal sampai model dibuat, dalam satu blok yang bisa dijalankan dari sel kosong.
Bagian datanya diambil dari sub-bab Menyatukan (1).

```python
import torch
from torch import nn
import matplotlib.pyplot as plt

# Data: garis lurus dari parameter yang diketahui
weight = 0.7
bias = 0.3
X = torch.arange(0, 1, 0.02).unsqueeze(dim=1)  # features
y = weight * X + bias                          # labels

# Bagi data: 80% training, 20% test
train_split = int(0.8 * len(X))
X_train, y_train = X[:train_split], y[:train_split]
X_test, y_test = X[train_split:], y[train_split:]

# Model regresi linear dengan nn.Linear
class LinearRegressionModelV2(nn.Module):
    def __init__(self):
        super().__init__()
        # Pakai nn.Linear() untuk membuat parameter model
        self.linear_layer = nn.Linear(in_features=1,
                                      out_features=1)

    # Forward: melewatkan data ke linear layer
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_layer(x)

# Atur seed dan buat instance
torch.manual_seed(42)
model_1 = LinearRegressionModelV2()

print(model_1)
print(model_1.state_dict())
```

Kode ini mencetak struktur model dan `state_dict` dengan nilai awal yang sama seperti di atas.

## Ringkasan

- `nn.Linear(in_features, out_features)` membuat `weight` dan `bias` secara otomatis.
- `forward` cukup melewatkan data ke layer.
- Ukuran input dan output bergantung pada data.
- Model PyTorch sebagian besar disusun dari layer siap pakai di `torch.nn`.
