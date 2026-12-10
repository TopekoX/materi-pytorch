# Membuat Data

## Learning objectives

- Menyiapkan notebook untuk bab klasifikasi.
- Membuat dataset lingkaran dengan `make_circles` dari Scikit-Learn.
- Mengeksplorasi data dengan pandas dan memvisualisasikannya dengan `matplotlib`.

Seperti biasa, langkah pertama dalam alur kerja adalah **data**. Semua masalah machine learning dimulai dari data,
karena kita tidak bisa membuat algoritma mempelajari pola dari data yang tidak ada. Di sini kita membuat dataset
kustom agar bisa fokus pada konsep alur kerjanya.

## Menyiapkan notebook

Buat notebook baru di Colab, beri nama sesuai bab (misalnya `02_pytorch_classification`), dan tulis judul serta
definisi singkat di sel markdown: *klasifikasi adalah masalah memprediksi apakah sesuatu itu satu hal atau hal lain*.
Tambahkan tautan ke sumber rujukan dan tempat bertanya.

## `make_circles`

Scikit-Learn adalah pustaka machine learning yang sangat populer. PyTorch berfokus pada deep learning, sedangkan
Scikit-Learn mencakup banyak hal di sekitar machine learning. Colab sudah menyediakannya.

```python
from sklearn.datasets import make_circles

# Buat 1000 sampel
n_samples = 1000

X, y = make_circles(n_samples,
                    noise=0.03,
                    random_state=42)

len(X), len(y)
```

```text title="Output"
(1000, 1000)
```

- `X` huruf kapital karena biasanya berupa matriks (fitur), dan `y` adalah label.
- `noise` menambahkan sedikit keacakan pada titik-titik.
- `random_state` setara dengan *random seed*: hasilnya bisa diulang.

Lihat lima sampel pertama:

```python
print(f"First 5 samples of X:\n {X[:5]}")
print(f"First 5 samples of y:\n {y[:5]}")
```

Nilainya sudah numerik, sehingga model bisa langsung mempelajarinya. Setiap sampel `X` punya **dua fitur** yang
berpasangan dengan **satu label** `y`. Label hanya berisi 0 dan 1, jadi ini **klasifikasi biner**. Jika labelnya
0, 1, dan 2, itu multiclass.

## Eksplorasi dengan pandas

Tidak ada cara pasti mengeksplorasi data. Visualisasi dan melihat sampel acak adalah cara yang bagus, terutama untuk
data besar seperti gambar atau teks.

```python
import pandas as pd

circles = pd.DataFrame({"X1": X[:, 0],
                        "X2": X[:, 1],
                        "label": y})
circles.head(10)
```

Tabel ini berisi dua kolom fitur (`X1`, `X2`) dan satu kolom label. Pola di angka-angka ini sulit dilihat, jadi kita
visualisasikan.

## Visualisasi

```python
import matplotlib.pyplot as plt

plt.scatter(x=X[:, 0],
            y=X[:, 1],
            c=y,
            cmap=plt.cm.RdYlBu);
```

`c=y` mewarnai titik menurut label, dan `cmap` menentukan peta warna (merah, kuning, biru). Hasilnya dua lingkaran
konsentris: satu merah dan satu biru.

Masalahnya: diberi dua angka (`X1` dan `X2`, koordinat sebuah titik), prediksi labelnya. Apakah titik ini biru atau
merah? Dengan kata lain, kita ingin model **memisahkan kedua lingkaran**.

!!! note "Toy dataset"
    Data yang berukuran cukup kecil untuk bereksperimen, tetapi cukup besar untuk mempraktikkan dasar-dasarnya disebut
    *toy dataset*. Ini istilah yang sering terdengar di machine learning. Dataset ini dari Scikit-Learn, yang punya
    "kotak mainan" berisi dataset klasifikasi lain yang bisa dicoba.

Pertanyaan berikutnya: berapa bentuk input dan output masalah ini, dan bagaimana membagi data menjadi training dan test?
Itu dibahas di sub-bab berikutnya.

## Ringkasan

- `make_circles` membuat dataset dua lingkaran dengan dua fitur dan label 0 atau 1, jadi masalahnya klasifikasi biner.
- Data bisa dieksplorasi lewat DataFrame pandas dan scatter plot.
- Tujuan: model yang bisa memisahkan lingkaran merah dan biru.
