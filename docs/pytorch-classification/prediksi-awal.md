# Prediksi Awal

## Learning objectives

- Membuat prediksi dengan model yang belum dilatih.
- Menyadari bahwa prediksi dan label harus dalam format yang sama.
- Memahami mengapa output model belum bisa dibandingkan langsung dengan label.

Sebelum melatih model, lihat dulu seperti apa prediksinya. Parameternya acak, jadi prediksinya pasti buruk.

!!! info "Tentang output"
    Output di halaman ini berasal dari menjalankan "Kode lengkap" di bagian bawah, memakai GPU dan PyTorch 2.15.
    Angka acak (bobot, logit, loss, akurasi) bisa sedikit berbeda di lingkunganmu.

## Membuat prediksi

Data uji harus berada di device yang sama dengan model, karena PyTorch menghitung di satu device. Pakai juga
`torch.inference_mode()`, seperti yang sudah biasa kita lakukan untuk prediksi.

```python
# Prediksi dengan model yang belum dilatih
with torch.inference_mode():
    untrained_preds = model_0(X_test.to(device))

print(f"Length of predictions: {len(untrained_preds)}, Shape: {untrained_preds.shape}")
print(f"Length of test samples: {len(y_test)}, Shape: {y_test.shape}")
print(f"\nFirst 10 predictions:\n{untrained_preds[:10]}")
print(f"\nFirst 10 test labels:\n{y_test[:10]}")
```

```text title="Output"
Length of predictions: 200, Shape: torch.Size([200, 1])
Length of test samples: 200, Shape: torch.Size([200])

First 10 predictions:
tensor([[-0.1269],
        [-0.0967],
        [-0.1908],
        [-0.1089],
        [-0.1667],
        [-0.1484],
        [-0.0826],
        [-0.0946],
        [-0.1918],
        [-0.0944]], device='cuda:0')

First 10 test labels:
tensor([1., 0., 1., 0., 1., 1., 0., 0., 1., 0.])
```

Jumlahnya sama (200), tetapi bentuknya berbeda: prediksi berbentuk `[200, 1]` sedangkan label `[200]`. Jangan
bingung antara `X_test.shape` (`[200, 2]`) dan `y_test.shape`. Saat memeriksa, bandingkan fitur dengan fitur dan
label dengan label.

Jika kamu lupa `torch.inference_mode()`, tensor hasilnya memuat `grad_fn` (pelacakan gradien). Itu kebiasaan yang kurang
baik untuk prediksi. Dengan `inference_mode()`, hal itu hilang.

## Prediksi dan label belum sebanding

Prediksinya jauh dari label ideal, dan lebih mendasar lagi, **formatnya berbeda**:

- Label adalah bilangan bulat, 0 atau 1.
- Prediksi adalah bilangan desimal (*float*) acak, bukan 0 atau 1.

Jika dibulatkan dengan `torch.round`, hampir semuanya menjadi 0. Dengan hanya dua kemungkinan (seperti kepala atau ekor),
akurasi yang diharapkan sekitar 50%.

Saat membuat dan mengevaluasi model, kita ingin prediksi dalam format yang sama dengan label. Langkah-langkah untuk
mencapainya dibahas nanti.

## Yang bisa disimpulkan

- `nn.Sequential` hanyalah cara lebih sederhana untuk membuat model yang melewati layer secara berurutan. Pada subclass,
  kita bebas membuat komputasi maju sekreatif apa pun.
- PyTorch membuat tensor `weight` dan `bias` sesuai bentuk layer. Jika layernya sangat banyak, PyTorch tetap membuat
  semua angka acak itu otomatis. Karena angkanya acak, prediksi awal buruk.
- Sebelum model bisa belajar, perlu dipilih loss function dan optimizer, lalu dibuat training loop.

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

# Prediksi dengan model yang belum dilatih
with torch.inference_mode():
    untrained_preds = model_0(X_test.to(device))

print(f"Length of predictions: {len(untrained_preds)}, Shape: {untrained_preds.shape}")
print(f"Length of test samples: {len(y_test)}, Shape: {y_test.shape}")
print(f"\nFirst 10 predictions:\n{untrained_preds[:10]}")
print(f"\nFirst 10 test labels:\n{y_test[:10]}")
```

## Ringkasan

- Prediksi dengan model yang belum dilatih buruk karena parameternya acak.
- Pindahkan data ke device yang sama dengan model, dan pakai `inference_mode()`.
- Prediksi (`[200, 1]`, desimal) dan label (`[200]`, 0 atau 1) belum berformat sama.
