# Loss, Optimizer, dan Akurasi

## Learning objectives

- Memilih loss function untuk klasifikasi: `nn.BCEWithLogitsLoss`.
- Memahami apa itu *logit* secara garis besar.
- Membuat optimizer dan fungsi akurasi sendiri.

Model sudah dibangun, sekarang kita memilih loss function dan optimizer. Ingat: loss function mengukur seberapa
salah prediksi model.

## Tiga komponen sebelum training

Bayangkan kamu belajar untuk ujian. Kamu mengerjakan soal latihan, memeriksa jawabanmu, lalu memperbaiki cara belajarmu.
Training model berjalan dengan cara yang sama, dan ada tiga alat yang kita siapkan:

| Alat | Seperti apa | Tugasnya |
| --- | --- | --- |
| **Loss function** | Pemeriksa jawaban | Menghitung seberapa salah tebakan model. Makin salah, makin besar angkanya |
| **Optimizer** | Pelajaran perbaikan | Mengubah isi model sedikit demi sedikit supaya tebakan berikutnya lebih baik |
| **Akurasi** | Nilai akhir | Menunjukkan berapa persen tebakan yang benar |

Cara kerjanya:

1. Model menebak.
2. **Loss function** menghitung seberapa salah tebakan itu. Angka ini yang ingin kita buat sekecil mungkin.
3. **Optimizer** memperbaiki model berdasarkan angka tersebut.
4. Ulangi. Dengan begitu tebakan model makin lama makin baik.

**Akurasi** tidak ikut memperbaiki model. Ia hanya angka yang mudah dibaca, misalnya "benar 90 dari 100 tebakan berarti 90%",
supaya kita tahu model sudah cukup baik atau belum.

Bagian-bagian berikut membahas pilihan untuk masing-masing alat.

## Memilih loss function

`nn.L1Loss` (mean absolute error) yang kita pakai untuk regresi **tidak cocok** untuk klasifikasi. Pilihan bergantung
pada masalahnya:

| Jenis masalah | Loss function (PyTorch) | Optimizer umum |
| --- | --- | --- |
| Regresi | `nn.L1Loss` (MAE), `nn.MSELoss` (MSE) | `torch.optim.SGD`, `torch.optim.Adam` |
| Klasifikasi biner | `nn.BCELoss`, `nn.BCEWithLogitsLoss` | SGD, Adam |
| Klasifikasi multiclass | `nn.CrossEntropyLoss` | SGD, Adam |

Regresi memprediksi angka. Memang pada contoh ini outputnya juga angka, tetapi angka itu berhubungan dengan sebuah kelas,
jadi ini klasifikasi. *Binary cross entropy* (BCE) dan *categorical cross entropy* (disebut juga cross entropy) adalah
loss untuk klasifikasi. Penjelasan matematisnya ada di artikel tentang *binary cross entropy / log loss*, yang bisa
dibaca sebagai bacaan tambahan. PyTorch sudah mengimplementasikan hitungannya.

Untuk optimizer, SGD dan Adam adalah dua yang paling umum dan berguna. Keduanya tidak selalu terbaik untuk setiap
masalah, tetapi cukup untuk membawa kita jauh. Paket `torch.optim` punya sekitar belasan pilihan lain.

### BCEWithLogitsLoss dan logit

Masalah kita klasifikasi biner, jadi kita pakai `nn.BCEWithLogitsLoss` (BCE adalah *binary cross entropy*).

**Logit**: dalam deep learning, istilah ini kurang lebih berarti keluaran mentah dari layer terakhir sebelum diberi fungsi
aktivasi (seperti sigmoid atau softmax). Konsepnya lebih jelas saat kita melihatnya di kode. Untuk sekarang, cukup
tahu bahwa output model kita saat ini adalah *logits*.

Ada dua pilihan loss biner:

- `nn.BCELoss`: meminta input sudah melewati fungsi aktivasi **sigmoid** sebelum masuk ke loss.
- `nn.BCEWithLogitsLoss`: **menggabungkan sigmoid dengan BCE dalam satu kelas**. Ini setara dengan `nn.Sequential`
  berisi `nn.Sigmoid()` lalu `nn.BCELoss()`.

Kita pakai `BCEWithLogitsLoss` karena menurut dokumentasi lebih **stabil secara numerik** daripada sigmoid biasa diikuti
BCE. Dengan menggabungkan operasi dalam satu layer, trik *log-sum-exp* dimanfaatkan untuk kestabilan numerik.

Fungsi aktivasi sigmoid dan softmax dibahas kemudian. Sebagai gambaran, pada tabel arsitektur sebelumnya: sigmoid untuk
output klasifikasi biner dan softmax untuk multiclass.

## Kode

```python
# Loss function
loss_fn = nn.BCEWithLogitsLoss()  # sudah ada sigmoid di dalamnya

# Optimizer
optimizer = torch.optim.SGD(params=model_0.parameters(),
                            lr=0.1)
```

`SGD` dengan `params=model_0.parameters()` berarti: optimizer, tolong perbarui parameter model terhadap loss, karena kita
ingin loss turun. Loss function dan optimizer bekerja berpasangan di training loop. Learning rate-nya 0.1.
Prinsipnya sama walau layernya 100 dan parameternya jutaan.

## Fungsi akurasi

Pada klasifikasi, akurasi adalah metrik evaluasi yang sangat membantu. Akurasi menjawab: dari 100 contoh, berapa persen yang
benar? Misalnya dari 100 lemparan koin, model menebak benar 99 kali, maka akurasinya 99%.

Setiap fungsi evaluasi (atau loss) membandingkan prediksi dengan label sebenarnya (*ground truth*):

```python
def accuracy_fn(y_true, y_pred):
    correct = torch.eq(y_true, y_pred).sum().item()
    acc = (correct / len(y_pred)) * 100
    return acc
```

- `torch.eq(y_true, y_pred)` memeriksa elemen mana yang sama.
- `.sum().item()` menjumlahkan yang benar dan mengubahnya menjadi satu angka Python.
- Hasilnya dibagi jumlah sampel, lalu dikali 100.

Ketiganya (loss function, optimizer, dan akurasi) akan dipakai bersama di training loop.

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

model_0 = nn.Sequential(
    nn.Linear(in_features=2, out_features=5),
    nn.Linear(in_features=5, out_features=1)
).to(device)

model_0

# Loss function
loss_fn = nn.BCEWithLogitsLoss()  # sudah ada sigmoid di dalamnya

# Optimizer
optimizer = torch.optim.SGD(params=model_0.parameters(),
                            lr=0.1)

def accuracy_fn(y_true, y_pred):
    correct = torch.eq(y_true, y_pred).sum().item()
    acc = (correct / len(y_pred)) * 100
    return acc
```

## Ringkasan

- Klasifikasi biner: `nn.BCEWithLogitsLoss` (sigmoid sudah menyatu, lebih stabil secara numerik). Multiclass: `nn.CrossEntropyLoss`.
- Optimizer SGD dan Adam adalah dua yang paling umum.
- *Logit* adalah keluaran mentah model sebelum fungsi aktivasi.
- Akurasi dihitung sebagai persentase prediksi yang benar.
