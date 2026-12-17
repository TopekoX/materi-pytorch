# Class Model

## Learning objectives

- Membangun model klasifikasi dengan dua layer `nn.Linear`.
- Memahami bahwa `in_features` harus cocok dengan `out_features` layer sebelumnya.
- Memindahkan model ke device target.

Sekarang kita buat model untuk memisahkan lingkaran merah dan biru. Pendekatannya sama seperti model `nn.Linear`
di bab sebelumnya, tetapi dengan dua layer.

## Kodenya

```python
class CircleModelV0(nn.Module):
    def __init__(self):
        super().__init__()
        # 2. Dua layer nn.Linear yang bisa menangani bentuk data kita
        self.layer_1 = nn.Linear(in_features=2, out_features=5)  # 2 fitur masuk, 5 fitur keluar
        self.layer_2 = nn.Linear(in_features=5, out_features=1)  # 5 fitur masuk, 1 fitur keluar

    # 3. Method forward yang mendefinisikan forward pass
    def forward(self, x):
        return self.layer_2(self.layer_1(x))  # x -> layer_1 -> layer_2 -> output

# 4. Buat instance model dan pindahkan ke device target
model_0 = CircleModelV0().to(device)
model_0
```

```text title="Output"
CircleModelV0(
  (layer_1): Linear(in_features=2, out_features=5, bias=True)
  (layer_2): Linear(in_features=5, out_features=1, bias=True)
)
```

Model dinamai `CircleModelV0` karena dipakai untuk memisahkan lingkaran. Instance-nya `model_0` karena ini model pertama
di bab ini.

Langkah-langkahnya:

1. **Subclass `nn.Module`.** Hampir semua model PyTorch adalah subclass `nn.Module` karena ia melakukan banyak hal
   berguna di balik layar.
2. **Buat dua layer `nn.Linear`** yang mampu menangani bentuk data kita.
3. **Definisikan `forward`** yang menguraikan komputasi maju model.
4. **Buat instance dan pindahkan ke device target.**

## Memilih `in_features` dan `out_features`

Layer harus mampu menangani bentuk data.

- `X_train` berbentuk `[800, 2]`, yaitu 800 sampel dengan dua angka per sampel. Jadi layer pertama harus menerima dua
  fitur: `in_features=2`. Jumlah fitur ini bergantung pada data. Di data lain bisa 100, atau jutaan.
- `out_features=5` pada layer pertama: kita **menaikkan** dua angka menjadi lima angka. Angka lima ini bebas
  (bisa 128 atau 256). Biasanya dipilih kelipatan 8 karena alasan efisiensi komputasi. Di sini dipakai lima agar sederhana.
- Aturan pokok: *makin banyak hidden unit, makin banyak kesempatan model mempelajari pola*. Dengan dua angka saja,
  model hanya punya dua angka untuk dipelajari, sedangkan dengan lima angka model punya lebih banyak. Tetapi ada
  batas atas, karena manfaatnya makin menurun. Jangan langsung memilih 10.000.
- `in_features` layer kedua **harus sama dengan** `out_features` layer pertama (di sini 5). Jika tidak, akan terjadi
  *shape mismatch error*.
- `out_features=1` pada layer kedua (output layer): menghasilkan satu angka, bentuknya sama dengan `y`.

### Mengapa `out_features` layer 1 sama dengan `in_features` layer 2

Alasannya sederhana: keluaran `layer_1` langsung menjadi masukan `layer_2`.

![Keluaran layer_1 berbentuk [N, 5] menjadi masukan layer_2 yang harus menerima 5 fitur; jika in_features diubah menjadi 3 terjadi shape mismatch error](../assets/images/class-model-features.svg)

- `layer_1` menerima `[N, 2]` dan menghasilkan `[N, 5]`, dengan `N` jumlah sampel.
- Tensor `[N, 5]` itu menjadi input `layer_2`, sehingga `layer_2` harus menerima lima fitur: `in_features=5`.
- Secara teknis, bobot `nn.Linear` berbentuk `[out_features, in_features]`. Perkalian matriks hanya bisa dilakukan jika
  dimensi dalamnya cocok. Jika `in_features` diubah menjadi 3, PyTorch menolaknya dengan *shape mismatch error*.

Jadi yang terikat hanya **sambungan antar layer**. Angka lima di tengah (jumlah *hidden unit*) bebas dipilih, asalkan
dipakai konsisten di kedua sisi. Dua ujungnya ditentukan oleh data: `in_features=2` mengikuti jumlah fitur input, dan
`out_features=1` mengikuti bentuk target `y`.

Setiap `nn.Linear` menerapkan transformasi linear pada input, dengan rumus yang sama dengan yang kita temui di bab
sebelumnya.

## Forward

```python
return self.layer_2(self.layer_1(x))
```

Data `x` masuk ke `layer_1`, keluaran `layer_1` masuk ke `layer_2`, dan keluaran `layer_2` adalah output. Untuk data
latih, `X_train` melewati layer pertama, lalu layer kedua, lalu keluar sebagai prediksi.

## Memeriksa device

```python
next(model_0.parameters()).device
```

```text title="Output"
device(type='cuda', index=0)
```

Hasilnya `cuda:0` jika GPU aktif, dan `cpu` jika tidak. Parameter model berada di device target.

Menulis model sebagai class juga membuatnya mudah dipindahkan ke file Python (misalnya `model.py`) lalu dipakai
ulang tanpa menulisnya kembali.

!!! warning "Perhatikan `self`"
    Salah ketik seperti lupa `self.` saat memanggil layer di `forward` akan menimbulkan error. Periksa pesan error
    dan nama atributnya.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan. `torch.manual_seed(42)` ditambahkan
sebelum model dibuat agar hasilnya bisa diulang.

```python
from sklearn.datasets import make_circles

# Buat 1000 sampel
n_samples = 1000

X, y = make_circles(n_samples,
                    noise=0.03,
                    random_state=42)

len(X), len(y)

import torch

X = torch.from_numpy(X).type(torch.float)
y = torch.from_numpy(y).type(torch.float)

X[:5], y[:5]

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X,
                                                    y,
                                                    test_size=0.2,
                                                    random_state=42)

len(X_train), len(X_test), len(y_train), len(y_test)

import torch
from torch import nn

# Siapkan kode device agnostic
device = "cuda" if torch.cuda.is_available() else "cpu"
device

torch.manual_seed(42)
torch.cuda.manual_seed(42)

class CircleModelV0(nn.Module):
    def __init__(self):
        super().__init__()
        # 2. Dua layer nn.Linear yang bisa menangani bentuk data kita
        self.layer_1 = nn.Linear(in_features=2, out_features=5)  # 2 fitur masuk, 5 fitur keluar
        self.layer_2 = nn.Linear(in_features=5, out_features=1)  # 5 fitur masuk, 1 fitur keluar

    # 3. Method forward yang mendefinisikan forward pass
    def forward(self, x):
        return self.layer_2(self.layer_1(x))  # x -> layer_1 -> layer_2 -> output

# 4. Buat instance model dan pindahkan ke device target
model_0 = CircleModelV0().to(device)
model_0

next(model_0.parameters()).device
```

## Ringkasan

- Model klasifikasi dibuat dari dua `nn.Linear`: `in_features=2, out_features=5`, lalu `in_features=5, out_features=1`.
- `in_features` layer berikutnya harus cocok dengan `out_features` layer sebelumnya.
- `forward` meneruskan data dari satu layer ke layer berikutnya.
- Model dipindahkan ke device target dengan `.to(device)`.
