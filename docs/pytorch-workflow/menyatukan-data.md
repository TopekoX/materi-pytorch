# Menyatukan (1): Data

## Learning objectives

- Membuat ulang data garis lurus dengan rumus regresi linear.
- Membagi data menjadi training dan test set.
- Memakai kembali fungsi `plot_predictions`.

Kita membuat data yang sama seperti sebelumnya, tetapi kali ini ditulis lebih cepat. Tujuannya mendapatkan
titik biru (data latih) yang dipakai model untuk memprediksi titik hijau (data uji).

## Data

Gunakan rumus regresi linear: `y = weight * features + bias`. Rumus ini bisa kamu temui dalam berbagai penamaan,
misalnya `y = mx + c` atau `y = a + bx`. Semuanya merujuk pada hal yang sama.

```python
# Parameter yang diketahui
weight = 0.7
bias = 0.3

# Buat data
start = 0
end = 1
step = 0.02
X = torch.arange(start, end, step).unsqueeze(dim=1)
y = weight * X + bias

X[:10], y[:10]
```

```text title="Output"
(tensor([[0.0000],
         [0.0200],
         [0.0400],
         [0.0600],
         [0.0800],
         [0.1000],
         [0.1200],
         [0.1400],
         [0.1600],
         [0.1800]]),
 tensor([[0.3000],
         [0.3140],
         [0.3280],
         [0.3420],
         [0.3560],
         [0.3700],
         [0.3840],
         [0.3980],
         [0.4120],
         [0.4260]]))
```

`weight` dan `bias` boleh diganti nilai lain, misalnya 0.1 dan 0.2. Prinsipnya sama: kita membangun model yang
mengestimasi nilai-nilai itu.

- `X` adalah **features** (huruf kapital karena biasanya berupa matriks), dan `y` adalah **labels**.
- `unsqueeze(dim=1)` menambah dimensi agar tidak terjadi error bentuk (*dimensionality*) nanti. Coba tanpa
  `unsqueeze` untuk melihat error-nya.

## Membagi data

```python
train_split = int(0.8 * len(X))
X_train, y_train = X[:train_split], y[:train_split]
X_test, y_test = X[train_split:], y[train_split:]

len(X_train), len(y_train), len(X_test), len(y_test)
```

```text title="Output"
(40, 40, 10, 10)
```

Pembagian 80/20 adalah yang umum. Pembagian lain seperti 70/30 atau 90/10 juga lazim dan bergantung pada
banyaknya data. Pada dataset besar, misalnya 100.000 sampel latih dan 20.000 sampel uji, rasionya biasanya mirip.

## Visualisasi

```python
plot_predictions(X_train, y_train, X_test, y_test)
```

![Plot data latih dan data uji](../assets/images/plot-data.svg)

Plot menampilkan titik biru dan hijau pada garis lurus, sama seperti sebelumnya. Jika `plot_predictions` belum
didefinisikan karena kamu mulai dari sel ini, salin dulu fungsinya dari sub-bab Visualisasi Data.

Data ini sudah berupa tensor karena dibuat dengan PyTorch. Langkah berikutnya: membangun model.

## Kode lengkap

Berikut semua kode di halaman ini dalam satu blok, sehingga bisa dijalankan dari sel kosong. Impornya sama
dengan yang disiapkan di sub-bab Device Agnostic, dan fungsi `plot_predictions` disalin dari sub-bab
Visualisasi Data.

```python
import torch
from torch import nn  # belum dipakai di sini, dipakai saat membangun model
import matplotlib.pyplot as plt

# 1. Parameter yang diketahui
weight = 0.7
bias = 0.3

# 2. Buat data
start = 0
end = 1
step = 0.02
X = torch.arange(start, end, step).unsqueeze(dim=1)  # features
y = weight * X + bias                                # labels

# 3. Bagi data: 80% training, 20% test
train_split = int(0.8 * len(X))
X_train, y_train = X[:train_split], y[:train_split]
X_test, y_test = X[train_split:], y[train_split:]

print(len(X_train), len(y_train), len(X_test), len(y_test))


# 4. Fungsi visualisasi (didefinisikan setelah data karena nilai bawaannya memakai data tersebut)
def plot_predictions(train_data=X_train,
                     train_labels=y_train,
                     test_data=X_test,
                     test_labels=y_test,
                     predictions=None):
    """
    Plots training data, test data and compares predictions.
    """
    plt.figure(figsize=(10, 7))

    # Data latih dengan warna biru
    plt.scatter(train_data, train_labels, c="b", s=4, label="Training data")

    # Data uji dengan warna hijau
    plt.scatter(test_data, test_labels, c="g", s=4, label="Testing data")

    # Jika ada prediksi, gambar dengan warna merah
    if predictions is not None:
        plt.scatter(test_data, predictions, c="r", s=4, label="Predictions")

    # Tampilkan legenda
    plt.legend(prop={"size": 14})


# 5. Tampilkan plot
plot_predictions(X_train, y_train, X_test, y_test)
```

```text title="Output"
40 40 10 10
```

Selain angka di atas, kode ini menampilkan plot yang sama dengan pada bagian Visualisasi.

## Ringkasan

- Data dibuat dengan `y = weight * X + bias` dan `unsqueeze(dim=1)`.
- Split 80/20 menghasilkan 40 sampel latih dan 10 sampel uji.
- `plot_predictions` dipakai ulang untuk visualisasi.
