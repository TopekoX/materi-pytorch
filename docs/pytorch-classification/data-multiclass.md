# Data Multiclass

## Learning objectives

- Membedakan klasifikasi biner dan multiclass.
- Membuat dataset multiclass dengan `make_blobs`.
- Mengubahnya menjadi tensor dan membaginya menjadi data latih dan uji.

Kita ulangi alur kerja yang sama, kali ini untuk masalah **multiclass**.

- **Biner**: satu hal atau yang lain, misalnya kucing atau anjing, spam atau bukan, penipuan atau bukan.
- **Multiclass**: lebih dari dua pilihan, misalnya kucing, anjing, atau ayam. Bisa 3, 25, atau ribuan kelas.

Perbedaan besar pada arsitektur: output memakai **softmax** (bukan sigmoid) dan loss-nya **cross entropy** (bukan binary
cross entropy). Selebihnya hampir sama.

## Membuat data

`make_blobs` dari Scikit-Learn membuat gugus (*blob*) titik:

```python
import torch
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split

# Hyperparameter pembuatan data
NUM_CLASSES = 4
NUM_FEATURES = 2
RANDOM_SEED = 42

# 1. Buat data multiclass
X_blob, y_blob = make_blobs(n_samples=1000,
                            n_features=NUM_FEATURES,
                            centers=NUM_CLASSES,
                            cluster_std=1.5,  # sebaran gugus
                            random_state=RANDOM_SEED)

# 2. Ubah menjadi tensor
X_blob = torch.from_numpy(X_blob).type(torch.float)
y_blob = torch.from_numpy(y_blob).type(torch.LongTensor)

# 3. Bagi menjadi data latih dan uji
X_blob_train, X_blob_test, y_blob_train, y_blob_test = train_test_split(X_blob,
                                                                        y_blob,
                                                                        test_size=0.2,
                                                                        random_state=RANDOM_SEED)

# 4. Visualisasi
plt.figure(figsize=(10, 7))
plt.scatter(X_blob[:, 0], X_blob[:, 1], c=y_blob, cmap=plt.cm.RdYlBu);
```

![Empat gugus titik](../assets/images/output-data-multiclass-0.png)

Penjelasan:

- Variabel ditulis dengan huruf kapital (`NUM_CLASSES`, dst.) sebagai tanda pengaturan yang bisa diubah di awal notebook.
- `centers=NUM_CLASSES` menentukan jumlah kelas (4).
- `cluster_std` mengatur sebaran. Jika 0, titik mengumpul rapat dan terlalu mudah. Nilai 1.5 membuatnya lebih sulit,
  sebagian titik merah bercampur dengan biru, sehingga model tidak akan sempurna.
- `y_blob` diubah ke `torch.LongTensor` (`int64`) karena label kelas pada `CrossEntropyLoss` berupa bilangan bulat,
  bukan float. Fitur `X_blob` tetap `float32`.
- Fitur ada dua dan kelas ada empat: model harus menarik garis di antara empat warna pada dua sumbu.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan.

```python
import torch
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split

# Hyperparameter pembuatan data
NUM_CLASSES = 4
NUM_FEATURES = 2
RANDOM_SEED = 42

# 1. Buat data multiclass
X_blob, y_blob = make_blobs(n_samples=1000,
                            n_features=NUM_FEATURES,
                            centers=NUM_CLASSES,
                            cluster_std=1.5,  # sebaran gugus
                            random_state=RANDOM_SEED)

# 2. Ubah menjadi tensor
X_blob = torch.from_numpy(X_blob).type(torch.float)
y_blob = torch.from_numpy(y_blob).type(torch.LongTensor)

# 3. Bagi menjadi data latih dan uji
X_blob_train, X_blob_test, y_blob_train, y_blob_test = train_test_split(X_blob,
                                                                        y_blob,
                                                                        test_size=0.2,
                                                                        random_state=RANDOM_SEED)

# 4. Visualisasi
plt.figure(figsize=(10, 7))
plt.scatter(X_blob[:, 0], X_blob[:, 1], c=y_blob, cmap=plt.cm.RdYlBu);
plt.show()
```

## Ringkasan

- Multiclass = lebih dari dua kelas; output memakai softmax dan loss cross entropy.
- `make_blobs` membuat dataset multiclass; `cluster_std` mengatur tingkat kesulitan.
- Fitur `float32`, label `LongTensor`, lalu `train_test_split`.
