# Model Non-Linear

## Learning objectives

- Menemukan fungsi aktivasi non-linear di `torch.nn`.
- Memahami cara kerja ReLU.
- Membuat `CircleModelV2` dengan ReLU di antara layer.

## Fungsi aktivasi di `torch.nn`

Hampir semua modul di `torch.nn` adalah layer atau fungsi yang bisa dipakai sebagai hidden layer, misalnya layer
pooling, padding, dan **fungsi aktivasi**. Semuanya melakukan operasi matematika pada input.

Di bagian *non-linear activations* dokumentasi ada banyak fungsi. Dua di antaranya sudah kita kenal:

- `nn.Sigmoid`: dipakai pada output klasifikasi biner.
- `nn.ReLU`: muncul di arsitektur klasifikasi sebelumnya.

## Cara kerja ReLU

ReLU (*rectified linear unit*) diterapkan elemen demi elemen pada tensor input:

- Input **negatif** diubah menjadi **0**.
- Input **positif** dibiarkan apa adanya.

Secara matematis, ReLU adalah `max(0, x)`. Grafiknya bukan garis lurus, sehingga ia adalah fungsi non-linear.
Jika ia linear, garisnya akan terus lurus.

Fungsi aktivasi **tidak punya parameter** yang harus dioptimalkan. Itu membuatnya efisien: setiap parameter tambahan
membutuhkan komputasi untuk disesuaikan. Umumnya ada kompromi di machine learning: lebih banyak parameter berarti
kemampuan belajar lebih besar, tetapi komputasi lebih besar juga.

## Membuat `CircleModelV2`

Strukturnya mirip `CircleModelV1`, hanya ditambah ReLU. Nilai `out_features` bisa diubah karena itu hyperparameter.

```python
from torch import nn

class CircleModelV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_1 = nn.Linear(in_features=2, out_features=10)
        self.layer_2 = nn.Linear(in_features=10, out_features=10)
        self.layer_3 = nn.Linear(in_features=10, out_features=1)
        self.relu = nn.ReLU()  # fungsi aktivasi non-linear

    def forward(self, x):
        # ReLU diletakkan di antara setiap layer
        return self.layer_3(self.relu(self.layer_2(self.relu(self.layer_1(x)))))

model_3 = CircleModelV2().to(device)
model_3
```

```text title="Output"
CircleModelV2(
  (layer_1): Linear(in_features=2, out_features=10, bias=True)
  (layer_2): Linear(in_features=10, out_features=10, bias=True)
  (layer_3): Linear(in_features=10, out_features=1, bias=True)
  (relu): ReLU()
)
```

Cara membaca `forward` (dari dalam ke luar): data masuk ke `layer_1` (operasi linear), hasilnya melewati ReLU
(nilai negatif menjadi nol), lalu masuk ke `layer_2` dan ReLU lagi, lalu `layer_3`. Keluaran terakhir tidak diberi aktivasi,
karena itu adalah **logit** yang nanti dilewatkan ke sigmoid. (Kita bisa saja menaruh `nn.Sigmoid` di sana, tetapi
`BCEWithLogitsLoss` memang meminta logit.)

Saat dicetak, `model_3` hanya menampilkan daftar modulnya (termasuk `relu`), bukan urutan pemakaiannya di `forward`.

`nn.ReLU` mengimplementasikan `max(0, x)`. Karena nol lebih besar daripada angka negatif, semua nilai negatif menjadi nol,
sedangkan nilai positif lebih besar dari nol sehingga dipertahankan.

## Tantangan

1. Coba apakah model ini sanggup bekerja pada data lingkaran. Tulis kode training-nya.
2. Buka **TensorFlow Playground**, bangun jaringan dengan dua hidden layer (lima neuron), learning rate 0.1, ubah aktivasi dari
   *Linear* menjadi *ReLU*, lalu tekan play.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan. `torch.manual_seed(42)` ditambahkan
sebelum model dibuat agar hasilnya bisa diulang.

```python
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles

n_samples = 1000
X, y = make_circles(n_samples,
                    noise=0.03,
                    random_state=42)

plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.RdBu);
plt.show()

import torch
from sklearn.model_selection import train_test_split

# Ubah data menjadi tensor
X = torch.from_numpy(X).type(torch.float)
y = torch.from_numpy(y).type(torch.float)

# Bagi menjadi data latih dan uji
X_train, X_test, y_train, y_test = train_test_split(X,
                                                    y,
                                                    test_size=0.2,
                                                    random_state=42)

X_train[:5], y_train[:5]

import torch
from torch import nn

# Siapkan kode device agnostic
device = "cuda" if torch.cuda.is_available() else "cpu"
device

torch.manual_seed(42)
torch.cuda.manual_seed(42)

from torch import nn

class CircleModelV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_1 = nn.Linear(in_features=2, out_features=10)
        self.layer_2 = nn.Linear(in_features=10, out_features=10)
        self.layer_3 = nn.Linear(in_features=10, out_features=1)
        self.relu = nn.ReLU()  # fungsi aktivasi non-linear

    def forward(self, x):
        # ReLU diletakkan di antara setiap layer
        return self.layer_3(self.relu(self.layer_2(self.relu(self.layer_1(x)))))

model_3 = CircleModelV2().to(device)
model_3
```

## Ringkasan

- Fungsi aktivasi non-linear tersedia di `torch.nn`, misalnya `nn.Sigmoid` dan `nn.ReLU`.
- ReLU = `max(0, x)`: negatif menjadi nol, positif tetap. Ia tidak punya parameter.
- `CircleModelV2` menaruh ReLU di antara layer linear; output terakhir tetap logit.
