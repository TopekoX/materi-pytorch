# Data ke Tensor

## Learning objectives

- Memeriksa bentuk input dan output data.
- Mengubah array NumPy menjadi tensor PyTorch bertipe `float32`.
- Membagi data menjadi training dan test set dengan `train_test_split`.

Data sudah siap, tetapi masih berupa array NumPy. Di bagian ini kita memeriksa bentuknya, mengubahnya menjadi tensor,
dan membaginya menjadi training dan test set.

!!! info "Tentang output"
    Output di halaman ini berasal dari menjalankan "Kode lengkap" di bagian bawah, memakai GPU dan PyTorch 2.15.
    Angka acak (bobot, logit, loss, akurasi) bisa sedikit berbeda di lingkunganmu.

## Bentuk input dan output

Kita memperhatikan bentuk input dan output karena machine learning banyak berurusan dengan representasi numerik
dalam bentuk tensor, dan **ketidakcocokan bentuk** adalah salah satu error paling sering. Misalnya bentuk input
dan output suatu layer tidak cocok. Karena itu kenali dulu data yang dipakai.

```python
X.shape, y.shape
```

```text title="Output"
((1000, 2), (1000,))
```

Ada 1000 sampel. `X` punya dua fitur per sampel, sedangkan `y` hanya satu angka per sampel (skalar, sehingga tidak
punya dimensi kedua). Jadi dua fitur `X` berpasangan dengan satu label `y`. Pada masalah lain, satu sampel bisa
diwakili 128 angka atau lebih, jadi jumlah fitur ini sangat fleksibel.

Lihat satu sampel pertama:

```python
X_sample = X[0]
y_sample = y[0]

print(f"Values for one sample of X: {X_sample} and the same for y: {y_sample}")
print(f"Shapes for one sample of X: {X_sample.shape} and the same for y: {y_sample.shape}")
```

```text title="Output"
Values for one sample of X: [0.75424625 0.23148074] and the same for y: 1
Shapes for one sample of X: (2,) and the same for y: ()
```

Dua fitur `X` dipakai untuk memprediksi satu angka `y`.

## Ubah menjadi tensor

Prinsip mengubah data menjadi tensor dan membuat split training dan test akan terus muncul pada hampir semua
dataset.

```python
import torch

X = torch.from_numpy(X).type(torch.float)
y = torch.from_numpy(y).type(torch.float)

X[:5], y[:5]
```

```text title="Output"
(tensor([[ 0.7542,  0.2315],
        [-0.7562,  0.1533],
        [-0.8154,  0.1733],
        [-0.3937,  0.6929],
        [ 0.4422, -0.8967]]), tensor([1., 1., 1., 1., 0.]))
```

- `torch.from_numpy` mengubah array NumPy menjadi tensor.
- `.type(torch.float)` mengubahnya ke `float32`. `torch.float` adalah alias untuk `float32`.

Mengapa harus diubah? Tipe bawaan array NumPy adalah `float64`, sedangkan tipe bawaan PyTorch adalah `float32`.
Jika dibiarkan `float64`, bisa terjadi error di kemudian hari. Karena itu kita pakai tipe bawaan PyTorch.

```python
type(X), X.dtype, y.dtype
```

```text title="Output"
(<class 'torch.Tensor'>, torch.float32, torch.float32)
```

## Training dan test set

Cara membagi yang sangat populer adalah pembagian **acak**. Titik-titik di data kita tersebar, jadi pembagian acak cocok.
Gunakan `train_test_split` dari Scikit-Learn. (Scikit-Learn, `matplotlib`, dan pandas memang saling melengkapi.)

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X,
                                                    y,
                                                    test_size=0.2,
                                                    random_state=42)

len(X_train), len(X_test), len(y_train), len(y_test)
```

```text title="Output"
(800, 200, 800, 200)
```

Hal yang perlu diperhatikan:

- Urutan hasilnya: `X_train`, `X_test`, `y_train`, `y_test`. Fitur dulu, lalu label. Training dulu, baru test.
- `test_size=0.2` berarti 20% data untuk test, dan 80% sisanya untuk training. Dengan 1000 sampel, 800 untuk training
  dan 200 untuk test.
- `random_state` mirip *random seed*. Karena ini kode Scikit-Learn, `torch.manual_seed` tidak berpengaruh padanya.
  Dengan `random_state` yang sama, hasil split-mu sama persis dengan yang di sini.

Data sudah disiapkan, diubah menjadi tensor, dan dibagi. Sekarang saatnya membangun model.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan.

```python
from sklearn.datasets import make_circles

# Buat 1000 sampel
n_samples = 1000

X, y = make_circles(n_samples,
                    noise=0.03,
                    random_state=42)

len(X), len(y)

X.shape, y.shape

X_sample = X[0]
y_sample = y[0]

print(f"Values for one sample of X: {X_sample} and the same for y: {y_sample}")
print(f"Shapes for one sample of X: {X_sample.shape} and the same for y: {y_sample.shape}")

import torch

X = torch.from_numpy(X).type(torch.float)
y = torch.from_numpy(y).type(torch.float)

X[:5], y[:5]

type(X), X.dtype, y.dtype

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X,
                                                    y,
                                                    test_size=0.2,
                                                    random_state=42)

len(X_train), len(X_test), len(y_train), len(y_test)
```

## Ringkasan

- Periksa bentuk `X` (1000, 2) dan `y` (1000,). Dua fitur memprediksi satu label.
- Ubah NumPy ke tensor dengan `torch.from_numpy(...).type(torch.float)` agar bertipe `float32`.
- `train_test_split(X, y, test_size=0.2, random_state=42)` membagi data menjadi 800 sampel latih dan 200 sampel uji.
