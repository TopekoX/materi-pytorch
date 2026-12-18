# Logit ke Softmax

## Learning objectives

- Melihat keluaran mentah model multiclass (logit) dan bentuknya.
- Memahami apa itu softmax dan mengapa dipakai pada klasifikasi multiclass.
- Mengubah logit menjadi probabilitas dengan softmax.
- Mengubah probabilitas menjadi label dengan `argmax`.

![Dari logit ke label](../assets/images/logits-to-labels.svg)

!!! info "Tentang output"
    Output di halaman ini berasal dari menjalankan "Kode lengkap" di bagian bawah, memakai GPU dan PyTorch 2.15.
    Angka acak (bobot, logit, loss, akurasi) bisa sedikit berbeda di lingkunganmu.

## Forward pass awal

Mari lewatkan data uji ke model:

```python
model_4.eval()
with torch.inference_mode():
    y_logits = model_4(X_blob_test.to(device))

y_logits[:10]
```

```text title="Output"
tensor([[-1.2549, -0.8112, -1.4795, -0.5696],
        [ 1.7168, -1.2270,  1.7367,  2.1010],
        [ 2.2400,  0.7714,  2.6020,  1.0107],
        [-0.7993, -0.3723, -0.9138, -0.5388],
        [-0.4332, -1.6117, -0.6891,  0.6852],
        [ 2.0878, -1.3728,  2.1248,  2.5052],
        [ 1.8310,  0.8851,  2.1674,  0.6006],
        [ 0.1412, -1.4742, -0.0360,  1.0373],
        [ 2.9426,  0.7047,  3.3670,  1.6184],
        [-0.0645, -1.5006, -0.2666,  0.8940]], device='cuda:0')
```

Jika data tidak dipindah dengan `.to(device)`, muncul error:

```
RuntimeError: Expected all tensors to be on the same device
```

Model ada di GPU (`cuda`) sedangkan data masih di CPU. Perhatikan juga bentuknya: untuk **satu** sampel, kini ada
**empat** angka, karena `out_features=4`. Itulah **logit**, keluaran mentah model.

## Ke probabilitas dan label

Untuk mengevaluasi dan melatih model, logit harus diubah menjadi probabilitas prediksi, lalu menjadi label prediksi.
Pada klasifikasi biner kita memakai sigmoid. Pada multiclass, ini dua perbedaan utamanya:

| | Biner | Multiclass |
| --- | --- | --- |
| Aktivasi output | sigmoid | **softmax** |
| Loss | binary cross entropy | **cross entropy** |

Dibutuhkan sedikit latihan untuk menghafalnya. Tabel arsitektur membantu mengingat.

### Apa itu softmax, dan mengapa dipakai?

**Softmax** adalah fungsi yang mengubah sekumpulan angka mentah (logit) menjadi **probabilitas yang jumlahnya tepat 1**.
Rumusnya, untuk logit `z` kelas ke-`i`:

```text
softmax(z_i) = exp(z_i) / jumlah semua exp(z_j)
```

Sebagai gambaran, ambil tiga kelas (pizza, steak, sushi) dengan logit `[2.0, 1.0, 0.0]`:

| Kelas | Logit | exp(logit) | Probabilitas |
| --- | --- | --- | --- |
| pizza | 2.0 | 7.389 | 0.665 |
| steak | 1.0 | 2.718 | 0.245 |
| sushi | 0.0 | 1.000 | 0.090 |
| Total | | 11.107 | 1.000 |

Prediksinya pizza, karena probabilitasnya tertinggi. Ada tiga alasan softmax dipakai:

1. **Logit mentah sulit ditafsirkan.** Keluaran layer terakhir bisa berupa angka apa saja: negatif, positif, besar,
   atau kecil. Setelah softmax, setiap angka berada di antara 0 dan 1 dan bisa dibaca sebagai tingkat keyakinan model
   pada kelas itu.
2. **Cocok untuk memilih satu dari banyak kelas.** Karena jumlahnya selalu 1, kelas-kelas saling bersaing: jika
   probabilitas satu kelas naik, yang lain turun. Ini sesuai dengan multiclass, yaitu satu label per sampel. Sigmoid
   tidak punya sifat ini, karena ia menilai tiap kelas sendiri-sendiri dan jumlahnya tidak harus 1.
3. **Perbedaan antarkelas diperjelas.** Fungsi `exp` memberi porsi lebih besar pada logit yang lebih besar, sehingga
   kelas dengan logit tertinggi menonjol.

Beberapa catatan penting:

- **Urutan kelas tidak berubah.** Softmax tidak mengubah kelas mana yang tertinggi, jadi `argmax` pada logit dan pada
  probabilitas memberi label yang sama. Softmax diperlukan terutama ketika kamu butuh nilai probabilitasnya.
- **Saat training, softmax tidak dipasang di dalam model.** `nn.CrossEntropyLoss` sudah memasukkan softmax di dalamnya
  dan meminta **logit**. Jadi model cukup mengeluarkan logit, sama seperti `BCEWithLogitsLoss` pada kasus biner.
- **Sigmoid untuk biner, softmax untuk multiclass.** Sigmoid menghasilkan satu probabilitas, softmax satu probabilitas
  per kelas.

### Softmax di PyTorch

```python
y_pred_probs = torch.softmax(y_logits, dim=1)

print(y_logits[:5])
print(y_pred_probs[:5])
```

```text title="Output"
tensor([[-1.2549, -0.8112, -1.4795, -0.5696],
        [ 1.7168, -1.2270,  1.7367,  2.1010],
        [ 2.2400,  0.7714,  2.6020,  1.0107],
        [-0.7993, -0.3723, -0.9138, -0.5388],
        [-0.4332, -1.6117, -0.6891,  0.6852]], device='cuda:0')
tensor([[0.1872, 0.2918, 0.1495, 0.3715],
        [0.2824, 0.0149, 0.2881, 0.4147],
        [0.3380, 0.0778, 0.4854, 0.0989],
        [0.2118, 0.3246, 0.1889, 0.2748],
        [0.1945, 0.0598, 0.1506, 0.5951]], device='cuda:0')
```

#### Apa arti `dim=1`?

`dim` menentukan **arah mana yang dihitung** oleh softmax. Lihat `y_logits` sebagai tabel: baris adalah satu sampel,
kolom adalah satu kelas. Misalnya tiga sampel dan empat kelas, bentuknya `[3, 4]`:

```text
                kelas 0  kelas 1  kelas 2  kelas 3
sampel 0   →      2.0      1.0      0.0     -1.0
sampel 1   →      0.5      0.5      3.0      0.0
sampel 2   →     -1.0      2.0      1.0      0.0
```

Setiap **sampel** membutuhkan probabilitas untuk keempat kelasnya, dan jumlahnya harus 1. Jadi softmax harus dihitung
**per baris**, yaitu ke samping di antara kelas-kelas milik satu sampel. Nomor dimensi di PyTorch dimulai dari 0:

| Arah | Artinya | Nilai `dim` |
| --- | --- | --- |
| Turun (antar sampel) | Membandingkan sampel berbeda pada satu kelas | `dim=0` |
| Ke samping (antar kelas) | Membandingkan kelas-kelas pada satu sampel | `dim=1` |

Karena yang kita mau adalah probabilitas antar kelas pada tiap sampel, dipakai `dim=1` (dimensi kedua). Untuk baris
sampel 0 pada tabel di atas, hasilnya sekitar `[0.644, 0.237, 0.087, 0.032]`, dan jumlahnya 1.

Jika salah memakai `dim=0`, tidak ada error, tetapi yang berjumlah 1 menjadi **kolomnya**, bukan barisnya. Hasilnya
tidak berarti, karena probabilitas antar kelas untuk satu sampel tidak lagi berjumlah 1.

Cara mengingatnya: **`dim=1` berarti hitung di dalam satu baris (satu sampel), di antara kelas-kelasnya.**

Beberapa hal yang bisa diamati pada `y_pred_probs`:

- Tidak ada nilai yang negatif.
- Jumlah probabilitas per sampel adalah 1 (`torch.sum(y_pred_probs[0])`).
- Setiap angka menyatakan seberapa yakin model bahwa sampel termasuk kelas ke-0, 1, 2, atau 3.

Cara kerja softmax: eksponen setiap elemen dibagi jumlah eksponen semua elemen, yaitu
`exp(x_i) / sum(exp(x))`. Seperti ReLU dan sigmoid sebelumnya, ini bisa kamu tiru sendiri dengan `torch.exp` dan `torch.sum`.

### Argmax

**Argmax** menjawab pertanyaan: *di urutan (indeks) ke berapa nilai yang paling besar?* Ia mengembalikan **nomor posisinya**,
bukan nilainya. Karena indeks kelas sama dengan nomor kelas (kelas 0, 1, 2, 3), indeks itulah label prediksi.

Perbandingannya dengan `max`:

- `torch.max(...)` mengembalikan **nilai** terbesar (misalnya probabilitas 0.3715).
- `torch.argmax(...)` mengembalikan **posisi** nilai terbesar (misalnya 3).

Contoh dari `y_pred_probs` di atas, untuk tiga sampel pertama (indeks dihitung dari 0):

| Sampel | Probabilitas kelas 0, 1, 2, 3 | Nilai terbesar | `argmax` (label prediksi) |
| --- | --- | --- | --- |
| 0 | 0.1872, 0.2918, 0.1495, **0.3715** | 0.3715 | 3 |
| 1 | 0.2824, 0.0149, 0.2881, **0.4147** | 0.4147 | 3 |
| 2 | 0.3380, 0.0778, **0.4854**, 0.0989 | 0.4854 | 2 |

Sama seperti softmax, argmax memakai `dim=1` agar dihitung **per baris**, yaitu di antara kelas-kelas pada satu sampel.
Tanpa `dim`, PyTorch meratakan seluruh tensor menjadi satu deret dan hanya memberi satu angka untuk semua sampel.

Karena softmax tidak mengubah urutan nilai, `torch.argmax(y_logits, dim=1)` memberi label yang sama dengan
`torch.argmax(y_pred_probs, dim=1)`. Softmax baru diperlukan jika kamu ingin melihat nilai probabilitasnya.

Kodenya:

```python
torch.max(y_pred_probs[0])      # nilai probabilitas terbesar sampel pertama
torch.argmax(y_pred_probs[0])   # indeks kelas dengan nilai terbesar

y_preds = torch.argmax(y_pred_probs, dim=1)
y_preds
```

```text title="Output"
tensor([3, 3, 2, 1, 3, 3, 2, 3, 2, 3, 3, 3, 3, 3, 3, 3, 3, 2, 3, 3, 3, 3, 3, 2,
        2, 2, 3, 3, 3, 3, 3, 1, 1, 2, 1, 2, 1, 3, 3, 2, 3, 3, 3, 2, 3, 3, 3, 3,
        3, 3, 1, 3, 3, 1, 3, 2, 3, 1, 3, 2, 2, 3, 3, 2, 2, 3, 3, 3, 3, 3, 3, 3,
        3, 3, 2, 3, 3, 3, 3, 1, 3, 2, 3, 2, 3, 3, 2, 3, 3, 2, 3, 3, 1, 3, 3, 3,
        1, 3, 3, 2, 3, 3, 3, 3, 2, 3, 1, 3, 3, 2, 1, 1, 3, 2, 2, 3, 3, 3, 1, 2,
        2, 3, 3, 1, 2, 3, 3, 3, 2, 3, 3, 2, 3, 2, 3, 3, 3, 3, 3, 1, 1, 3, 2, 2,
        2, 2, 3, 3, 3, 2, 2, 1, 3, 2, 3, 3, 3, 3, 2, 3, 2, 3, 3, 2, 3, 3, 2, 3,
        2, 2, 2, 3, 3, 1, 1, 1, 1, 1, 3, 1, 3, 2, 2, 3, 2, 2, 3, 3, 2, 2, 3, 3,
        1, 3, 2, 3, 3, 1, 2, 3], device='cuda:0')
```

`y_preds` kini berformat sama dengan `y_blob_test`. Banyak yang masih salah, karena model belum dilatih dan prediksinya
masih berasal dari angka acak. Setelah training, prediksi akan makin mendekati label sebenarnya.

## Alur lengkap

1. **Logit**: keluaran mentah model.
2. **Probabilitas prediksi**: `torch.softmax(logit, dim=1)`.
3. **Label prediksi**: `torch.argmax(probabilitas, dim=1)`.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan. `torch.manual_seed(42)` ditambahkan
sebelum model dibuat agar hasilnya bisa diulang.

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

device = "cuda" if torch.cuda.is_available() else "cpu"
device

torch.manual_seed(42)
torch.cuda.manual_seed(42)

from torch import nn

class BlobModel(nn.Module):
    def __init__(self, input_features, output_features, hidden_units=8):
        """Menginisialisasi model klasifikasi multiclass.

        Args:
            input_features (int): Jumlah fitur input model.
            output_features (int): Jumlah fitur output (jumlah kelas).
            hidden_units (int): Jumlah hidden unit antar layer, bawaan 8.
        """
        super().__init__()
        self.linear_layer_stack = nn.Sequential(
            nn.Linear(in_features=input_features, out_features=hidden_units),
            # nn.ReLU(),  # bisa disisipkan di antara layer (apakah data ini perlu?)
            nn.Linear(in_features=hidden_units, out_features=hidden_units),
            # nn.ReLU(),
            nn.Linear(in_features=hidden_units, out_features=output_features)
        )

    def forward(self, x):
        return self.linear_layer_stack(x)

model_4 = BlobModel(input_features=2,
                    output_features=4,
                    hidden_units=8).to(device)
model_4

model_4.eval()
with torch.inference_mode():
    y_logits = model_4(X_blob_test.to(device))

y_logits[:10]

y_pred_probs = torch.softmax(y_logits, dim=1)

print(y_logits[:5])
print(y_pred_probs[:5])

torch.max(y_pred_probs[0])      # nilai probabilitas terbesar sampel pertama
torch.argmax(y_pred_probs[0])   # indeks kelas dengan nilai terbesar

y_preds = torch.argmax(y_pred_probs, dim=1)
y_preds
```

## Ringkasan

- Model multiclass mengeluarkan satu logit per kelas untuk setiap sampel.
- Softmax mengubah logit menjadi probabilitas yang tidak negatif dan berjumlah 1.
- `argmax` mengembalikan posisi (indeks) nilai terbesar, dan itulah nomor kelas prediksi; pakai `dim=1` agar dihitung per sampel.
- Softmax dipakai karena membuat kelas saling bersaing (jumlah 1) dan mudah dibaca sebagai keyakinan; saat training, `CrossEntropyLoss` sudah memuat softmax sehingga model cukup mengeluarkan logit.
- `argmax` mengambil indeks probabilitas terbesar sebagai label prediksi.
- Data dan model harus berada di device yang sama.
