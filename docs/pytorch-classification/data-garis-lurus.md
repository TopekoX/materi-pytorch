# Data Garis Lurus

## Learning objectives

- Memahami strategi mengecilkan masalah untuk mencari sumber kegagalan.
- Membuat ulang data garis lurus untuk regresi.
- Memeriksa bentuk input dan output sebelum memakai model.

Model kita sejauh ini gagal memisahkan titik biru dari merah. Sebelum menambah kerumitan lagi, kita mundur selangkah
dan memakai trik pemecahan masalah.

## Kecilkan masalahnya

Trik yang sering membantu, terutama untuk neural network (dan machine learning secara umum): **uji masalah yang lebih kecil
terlebih dulu.** Kita tahu di bab sebelumnya ada model yang berhasil mempelajari garis lurus. Jadi kita buat dataset
garis lurus untuk memeriksa apakah model yang sedang kita bangun bisa belajar *apa pun*. Jika ya, kita tambah kerumitan secara
bertahap sampai masalah besarnya terpecahkan.

Prinsip yang sama berlaku untuk dataset besar. Mulailah dari sebagian kecilnya. Untuk model besar, mulailah dari model
kecil.

## Mengapa datanya berbentuk regresi?

Data garis lurus ini sengaja dibuat sebagai masalah **regresi**, bukan klasifikasi. Ada dua alasan.

**1. Memisahkan penyebab kegagalan.** `model_1` gagal pada data lingkaran (akurasi sekitar 50%). Ada dua kemungkinan
penyebabnya:

- kodenya yang salah (training loop, loss function, optimizer, atau bentuk tensor), atau
- modelnya memang tidak cocok untuk data melingkar.

Jika model dengan arsitektur yang sama bisa belajar pada masalah yang sangat mudah, berarti kodenya benar. Dengan begitu
sumber masalahnya menyempit ke kemampuan model terhadap data lingkaran.

**2. Garis lurus memang masalah regresi.** Rumus `y = 0.7 * X + 0.3` menghasilkan **angka kontinu**, bukan pilihan kelas 0
atau 1. Konsekuensinya, beberapa bagian kode ikut berubah:

| Bagian | Klasifikasi (lingkaran) | Regresi (garis lurus) |
| --- | --- | --- |
| Loss function | `nn.BCEWithLogitsLoss` | `nn.L1Loss` |
| Sigmoid dan pembulatan ke label | dipakai | tidak dipakai |
| `in_features` layer pertama | 2 (dua fitur) | 1 (satu fitur) |

Kita sudah tahu dari bab sebelumnya bahwa model linear bisa mempelajari garis ini. Jadi jika `model_2` berhasil di sini,
itu bukti bahwa kode dan alur training sehat, dan `model_1` gagal pada lingkaran karena **semua layernya linear**,
sedangkan datanya non-linear. Penyebabnya bukan kurangnya parameter.

Alurnya: kecilkan masalah, uji pada kasus yang pasti bisa, lalu naikkan kerumitan lagi.

## Membuat data

Datanya sama seperti bab sebelumnya, tetapi diberi nama `X_regression` dan `y_regression` karena ini regresi
(memprediksi angka), bukan klasifikasi, dan agar tidak menimpa `X` dan `y` yang sudah ada.

```python
# Parameter yang diketahui
weight = 0.7
bias = 0.3
start = 0
end = 1
step = 0.01

# Buat data
X_regression = torch.arange(start, end, step).unsqueeze(dim=1)
y_regression = weight * X_regression + bias  # rumus regresi linear (tanpa epsilon)

len(X_regression)
```

```text title="Output"
100
```

Ada 100 sampel, satu nilai `X` untuk satu nilai `y`. Rumusnya adalah versi sederhana regresi linear, tanpa suku galat.

## Training dan test split

```python
train_split = int(0.8 * len(X_regression))
X_train_regression, y_train_regression = X_regression[:train_split], y_regression[:train_split]
X_test_regression, y_test_regression = X_regression[train_split:], y_regression[train_split:]

len(X_train_regression), len(X_test_regression), len(y_train_regression), len(y_test_regression)
```

```text title="Output"
(80, 20, 80, 20)
```

Nama variabelnya panjang, tetapi itu menjaganya terpisah dari data klasifikasi.

## Visualisasi

`plot_predictions` yang kita buat di bab sebelumnya sudah ada di `helper_functions.py`, jadi tinggal diimpor. Itulah gunanya
file helper: kode yang sudah ditulis tidak perlu diketik ulang.

```python
plot_predictions(train_data=X_train_regression,
                 train_labels=y_train_regression,
                 test_data=X_test_regression,
                 test_labels=y_test_regression);
```

![Data latih dan uji pada garis lurus](../assets/images/output-data-garis-lurus-2.png)

Hasilnya titik biru (latih) dan hijau (uji) pada garis lurus.

## Apakah `model_1` bisa dipakai?

Pertanyaan untuk dipikirkan: apakah `model_1` cocok untuk data ini? Perhatikan bentuk input dan output. Data
regresi hanya punya **satu fitur per sampel**, sedangkan `model_1` dibuat untuk dua fitur. Jawabannya dibahas di
sub-bab berikutnya.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan.

```python
import matplotlib.pyplot as plt

import torch

import requests
from pathlib import Path

# Unduh helper functions jika belum ada
if Path("helper_functions.py").is_file():
    print("helper_functions.py already exists, skipping download")
else:
    print("Downloading helper_functions.py")
    request = requests.get("https://raw.githubusercontent.com/mrdbourke/pytorch-deep-learning/main/helper_functions.py")
    with open("helper_functions.py", "wb") as f:
        f.write(request.content)

from helper_functions import plot_predictions, plot_decision_boundary

# Parameter yang diketahui
weight = 0.7
bias = 0.3
start = 0
end = 1
step = 0.01

# Buat data
X_regression = torch.arange(start, end, step).unsqueeze(dim=1)
y_regression = weight * X_regression + bias  # rumus regresi linear (tanpa epsilon)

len(X_regression)

train_split = int(0.8 * len(X_regression))
X_train_regression, y_train_regression = X_regression[:train_split], y_regression[:train_split]
X_test_regression, y_test_regression = X_regression[train_split:], y_regression[train_split:]

len(X_train_regression), len(X_test_regression), len(y_train_regression), len(y_test_regression)

plot_predictions(train_data=X_train_regression,
                 train_labels=y_train_regression,
                 test_data=X_test_regression,
                 test_labels=y_test_regression);
plt.show()
```

## Ringkasan

- Cara memecahkan masalah besar: uji masalah yang lebih kecil dan sudah diketahui berhasil.
- Data dibuat sebagai regresi agar bisa memastikan kode sehat: jika model bisa belajar garis lurus, kegagalan pada lingkaran berasal dari kelinearan model.
- Dataset garis lurus (100 sampel, 80 latih dan 20 uji) dibuat ulang untuk menguji kemampuan belajar model.
- `helper_functions.py` menyimpan fungsi yang bisa dipakai ulang, seperti `plot_predictions`.
