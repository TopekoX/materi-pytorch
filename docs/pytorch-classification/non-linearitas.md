# Non-Linearitas

## Learning objectives

- Membedakan fungsi linear (garis lurus) dan non-linear (garis tidak lurus).
- Memahami mengapa model hanya dengan layer linear tidak cukup untuk data melingkar.
- Membuat ulang data lingkaran dan mengubahnya menjadi tensor serta train/test split.

!!! info "Tentang output"
    Output di halaman ini berasal dari menjalankan "Kode lengkap" di bagian bawah, memakai GPU dan PyTorch 2.15.
    Angka acak (bobot, logit, loss, akurasi) bisa sedikit berbeda di lingkunganmu.

## Garis lurus dan bukan garis lurus

- **Linear** artinya garis lurus.
- **Non-linear** artinya garis yang tidak lurus (melengkung).

Pada dasarnya, jaringan saraf adalah kombinasi (bisa sangat banyak) dari fungsi **linear** dan **non-linear**. Model kita
sebelumnya hanya diberi kemampuan menarik garis lurus, sedangkan datanya melengkung. Pantas tidak berhasil. Walau
sederhana, dataset ini membutuhkan non-linearitas.

Sebagai gambaran, bayangkan model pendeteksi pizza pada gambar. Gambar pizza tidak mungkin dimodelkan hanya dengan garis
lurus, dan menulis aturan secara manual untuk mengenali ratusan jenis makanan akan membuat program sangat besar. Sebagai
gantinya, model deep learning diberi kemampuan memakai fungsi linear dan non-linear, lalu **menyusun layer-layer itu**.
Model sendiri yang mencari pola dan garis apa yang perlu ditarik. Prinsipnya sama untuk pizza, sushi, atau lingkaran biru
dan merah.

!!! question "Bagian yang hilang"
    Pola apa yang bisa digambar jika kita diberi garis lurus dan garis tidak lurus dalam jumlah yang sangat banyak?
    (Dalam praktik jumlahnya terbatas, bisa jutaan parameter.) Kombinasi keduanya memberi jaringan saraf kemampuan membuat
    pola rumit, dari memisahkan dua lingkaran sampai menjadi bagian sistem penglihatan mobil tanpa pengemudi.

## Membuat ulang data lingkaran

Datanya sama dengan yang tadi. Kita buat ulang lengkap dengan visualisasinya:

```python
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles

n_samples = 1000
X, y = make_circles(n_samples,
                    noise=0.03,
                    random_state=42)

plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.RdBu);
```

![Scatter plot dua lingkaran merah dan biru](../assets/images/output-non-linearitas-0.png)

Ini membuat dua lingkaran, satu merah dan satu biru. `cmap=plt.cm.RdBu` memberi warna merah-biru yang lebih hidup. Estetika
juga penting di machine learning.

## Ke tensor dan train/test split

```python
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
```

```text title="Output"
(tensor([[ 0.6579, -0.4651],
        [ 0.6319, -0.7347],
        [-1.0086, -0.1240],
        [-0.9666, -0.2256],
        [-0.1666,  0.7994]]), tensor([1., 0., 0., 0., 1.]))
```

Tensor dikonversi ke `torch.float` karena NumPy memakai `float64` secara bawaan, sedangkan PyTorch bekerja dengan
`float32`. NumPy dipakai luas di banyak pustaka (pandas, scikit-learn, matplotlib), sedangkan kita memakai PyTorch untuk
memanfaatkan autograd dan GPU.

Data sudah siap. Selanjutnya kita bangun model dengan non-linearitas.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan.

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
```

## Ringkasan

- Linear = garis lurus, non-linear = bukan garis lurus.
- Jaringan saraf menggabungkan fungsi linear dan non-linear untuk menemukan pola.
- Data lingkaran dibuat ulang dengan `make_circles`, diubah ke `torch.float`, lalu dibagi dengan `train_test_split`.
