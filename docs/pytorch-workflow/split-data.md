# Data Latih dan Uji

## Learning objectives

- Memahami tiga himpunan data: training, validation, dan test.
- Memahami arti *generalization*.
- Membagi data menjadi training set dan test set.

Membagi data adalah salah satu konsep terpenting di machine learning. Dari sisi data, inilah hal nomor satu yang
perlu kamu sadari.

## Tiga himpunan data

Bayangkan kamu kuliah:

| Himpunan | Analogi | Fungsi |
| --- | --- | --- |
| **Training set** | Materi kuliah | Tempat model belajar pola |
| **Validation set** | Ujian latihan (misalnya ujian tengah semester) | Menyetel dan memilih model |
| **Test set** | Ujian akhir | Menguji apakah model benar-benar belajar dan siap dipakai |

Tujuan semuanya adalah **generalization**, yaitu kemampuan model machine learning atau deep learning bekerja
baik pada data yang belum pernah dilihatnya. Model dilatih dari data latih, lalu dipakai di aplikasi saat
data baru terus datang. Model hanya bisa mengambil keputusan yang baik jika pola dari training set cukup
bisa diterapkan ke data baru.

Poin pentingnya: **saat belajar, model tidak boleh melihat validation set maupun test set.**

Contoh pembagian 100 data: 70 untuk training, 15 untuk validation, dan 15 untuk test.

![Pembagian data](../assets/images/data-split.svg)

### Berapa besar masing-masing?

| Himpunan | Porsi umum | Dipakai |
| --- | --- | --- |
| Training | 60 sampai 80% | Selalu |
| Validation | 10 sampai 20% | Sering, tapi tidak selalu |
| Test | 10 sampai 20% | Selalu |

Data contoh kita sederhana, jadi cukup training set dan test set.

## Membuat split

Kita punya 50 pasang `X` dan `y`. Ambil batas atas, yaitu 80% untuk training dan 20% untuk test, pembagian
yang sangat umum.

```python
# Buat split 80/20
train_split = int(0.8 * len(X))
train_split
```

```text title="Output"
40
```

Gunakan *slicing* untuk mengambil semua sampel sampai `train_split` sebagai training dan sisanya sebagai test:

```python
X_train, y_train = X[:train_split], y[:train_split]
X_test, y_test = X[train_split:], y[train_split:]

len(X_train), len(y_train), len(X_test), len(y_test)
```

```text title="Output"
(40, 40, 10, 10)
```

Ada 40 fitur dan 40 label untuk training, serta 10 fitur dan 10 label untuk test. Model akan belajar dari 40
sampel itu untuk memprediksi 10 sampel sisanya.

!!! note "Banyak nama untuk hal yang sama"
    *Training set* juga sering disebut *training split*. Begitu juga *test set* dan *test split*.

Cara membagi di sini sengaja sederhana karena datanya sederhana. Salah satu cara populer adalah
`train_test_split` dari Scikit-Learn, yang menambahkan unsur acak saat membagi. Cara itu dibahas nanti.

Membuat training set dan test set yang tepat adalah salah satu tantangan terbesar di machine learning.

## Ringkasan

- Tiga himpunan: training (belajar), validation (menyetel), test (menguji). Training dan test selalu ada.
- Tujuannya generalization: bekerja baik pada data yang belum pernah dilihat.
- Data contoh dibagi 80% (40 sampel) untuk training dan 20% (10 sampel) untuk test.
