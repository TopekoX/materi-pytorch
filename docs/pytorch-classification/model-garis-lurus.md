# Model di Garis Lurus

## Learning objectives

- Menyesuaikan `in_features` agar cocok dengan data regresi.
- Melatih model yang sama arsitekturnya dengan `model_1` pada data garis lurus.
- Menyimpulkan bahwa masalahnya ada pada kelinearan model, bukan kapasitas belajar.

Data regresi hanya memiliki satu fitur per sampel, jadi `model_1` perlu disesuaikan sedikit.

!!! info "Tentang output"
    Output di halaman ini berasal dari menjalankan "Kode lengkap" di bagian bawah, memakai GPU dan PyTorch 2.15.
    Angka acak (bobot, logit, loss, akurasi) bisa sedikit berbeda di lingkunganmu.

## Menyesuaikan model

- `in_features` harus berubah dari **2** menjadi **1**, karena ada satu fitur per label.
- `out_features` tetap **1**, karena kita ingin satu angka keluar.

Kita membuat `model_2` dengan arsitektur yang sama seperti `model_1`, tetapi memakai `nn.Sequential`
(cara yang lebih cepat):

```python
model_2 = nn.Sequential(
    nn.Linear(in_features=1, out_features=10),
    nn.Linear(in_features=10, out_features=10),
    nn.Linear(in_features=10, out_features=1)
).to(device)

model_2
```

```text title="Output"
Sequential(
  (0): Linear(in_features=1, out_features=10, bias=True)
  (1): Linear(in_features=10, out_features=10, bias=True)
  (2): Linear(in_features=10, out_features=1, bias=True)
)
```

Layer kedua menerima 10 fitur karena layer pertama mengeluarkan 10. Kita menaikkan dari satu fitur menjadi sepuluh agar
model punya sebanyak mungkin parameter untuk dipakai belajar. Angka ini bisa lebih besar, tetapi ada batas atasnya,
yang akan kamu temukan lewat pengalaman.

Data melewati layer pertama, kedua, lalu ketiga. Setiap layer menjalankan method `forward`-nya sendiri, dan pada
`nn.Linear` itu adalah transformasi linear.

## Loss function dan optimizer

Karena ini **regresi**, loss function-nya kembali ke `nn.L1Loss`. Optimizer tetap SGD.

```python
loss_fn = nn.L1Loss()
optimizer = torch.optim.SGD(model_2.parameters(),
                            lr=0.1)
```

## Training dan testing loop

```python
torch.manual_seed(42)
torch.cuda.manual_seed(42)

epochs = 1000

# Data ke device target
X_train_regression, y_train_regression = X_train_regression.to(device), y_train_regression.to(device)
X_test_regression, y_test_regression = X_test_regression.to(device), y_test_regression.to(device)

for epoch in range(epochs):
    ### Training
    model_2.train()
    y_pred = model_2(X_train_regression)
    loss = loss_fn(y_pred, y_train_regression)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    ### Testing
    model_2.eval()
    with torch.inference_mode():
        test_pred = model_2(X_test_regression)
        test_loss = loss_fn(test_pred, y_test_regression)

    # Cetak setiap 100 epoch
    if epoch % 100 == 0:
        print(f"Epoch: {epoch} | Train loss: {loss:.5f} | Test loss: {test_loss:.5f}")
```

```text title="Output"
Epoch: 0 | Train loss: 0.75986 | Test loss: 0.54143
Epoch: 100 | Train loss: 0.09309 | Test loss: 0.02901
Epoch: 200 | Train loss: 0.07376 | Test loss: 0.02850
Epoch: 300 | Train loss: 0.06745 | Test loss: 0.00615
Epoch: 400 | Train loss: 0.06107 | Test loss: 0.02004
Epoch: 500 | Train loss: 0.05698 | Test loss: 0.01061
Epoch: 600 | Train loss: 0.04857 | Test loss: 0.01326
Epoch: 700 | Train loss: 0.06109 | Test loss: 0.02127
Epoch: 800 | Train loss: 0.05599 | Test loss: 0.01426
Epoch: 900 | Train loss: 0.05571 | Test loss: 0.00603
```

Seluruh loop training dan testing ini hanya sekitar sepuluh baris kode. Nanti bisa dibungkus menjadi fungsi.

Catatan:

- Tidak ada akurasi, karena ini regresi.
- Jika data tidak berada di device yang sama dengan model, kode akan error.
- Loss turun, jadi model belajar sesuatu. Jika learning rate diubah menjadi `0.01`, loss pada data uji bisa turun
  lebih rendah lagi. Cobalah mengubah nilai-nilai ini sendiri. Itu salah satu cara terbaik untuk memahami apa yang terjadi.

## Memeriksa prediksi

Loss yang turun belum cukup, jadi kita lihat gambarnya.

```python
model_2.eval()
with torch.inference_mode():
    y_preds = model_2(X_test_regression)

plot_predictions(train_data=X_train_regression.cpu(),
                 train_labels=y_train_regression.cpu(),
                 test_data=X_test_regression.cpu(),
                 test_labels=y_test_regression.cpu(),
                 predictions=y_preds.cpu());
```

![Prediksi model_2 dibandingkan data latih dan uji](../assets/images/output-model-garis-lurus-3.png)

Kenapa `.cpu()`? Tanpa itu muncul error:

```
TypeError: can't convert cuda:0 device type tensor to numpy.
```

Penyebabnya, `plot_predictions` memakai `matplotlib`, yang bergantung pada NumPy, dan NumPy bekerja di CPU, bukan GPU. Pesan
error-nya menyarankan memanggil `Tensor.cpu()` sebelum memakai tensor dengan NumPy.

Hasilnya: titik merah (prediksi) mengikuti arah titik hijau, tetapi pada percobaan ini masih berjarak. Dengan `L1Loss`
dan `lr=0.1`, parameter bisa bolak-balik di sekitar nilai terbaik, sehingga hasil akhir bergantung pada epoch terakhir.
Coba `lr=0.01`: prediksinya menjadi jauh lebih dekat.

## Kesimpulan

- Arsitektur yang sama dengan `model_1` **mampu belajar** pada data garis lurus, dengan sedikit penyesuaian: `in_features`,
  loss function, dan learning rate. Jadi model punya kapasitas untuk belajar.
- Berarti ada sesuatu yang belum kita pakai. Apakah datanya (lingkaran) yang tidak bisa dipelajari, atau modelnya?
- Model kita hanya tersusun dari fungsi **linear**, yaitu garis lurus. Data lingkaran punya sifat **non-linear**.

Petunjuk untuk sub-bab berikutnya: buka dokumentasi `torch.nn` dan lihat bagian *non-linear activations*. Satu fungsi
aktivasi non-linear sebenarnya sudah kita pakai di notebook ini.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan. `torch.manual_seed(42)` ditambahkan
sebelum model dibuat agar hasilnya bisa diulang.

```python
import torch
from torch import nn

# Siapkan kode device agnostic
device = "cuda" if torch.cuda.is_available() else "cpu"
device

import matplotlib.pyplot as plt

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

torch.manual_seed(42)
torch.cuda.manual_seed(42)

model_2 = nn.Sequential(
    nn.Linear(in_features=1, out_features=10),
    nn.Linear(in_features=10, out_features=10),
    nn.Linear(in_features=10, out_features=1)
).to(device)

model_2

loss_fn = nn.L1Loss()
optimizer = torch.optim.SGD(model_2.parameters(),
                            lr=0.1)

torch.manual_seed(42)
torch.cuda.manual_seed(42)

epochs = 1000

# Data ke device target
X_train_regression, y_train_regression = X_train_regression.to(device), y_train_regression.to(device)
X_test_regression, y_test_regression = X_test_regression.to(device), y_test_regression.to(device)

for epoch in range(epochs):
    ### Training
    model_2.train()
    y_pred = model_2(X_train_regression)
    loss = loss_fn(y_pred, y_train_regression)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    ### Testing
    model_2.eval()
    with torch.inference_mode():
        test_pred = model_2(X_test_regression)
        test_loss = loss_fn(test_pred, y_test_regression)

    # Cetak setiap 100 epoch
    if epoch % 100 == 0:
        print(f"Epoch: {epoch} | Train loss: {loss:.5f} | Test loss: {test_loss:.5f}")

model_2.eval()
with torch.inference_mode():
    y_preds = model_2(X_test_regression)

plot_predictions(train_data=X_train_regression.cpu(),
                 train_labels=y_train_regression.cpu(),
                 test_data=X_test_regression.cpu(),
                 test_labels=y_test_regression.cpu(),
                 predictions=y_preds.cpu());
plt.show()
```

## Ringkasan

- Ganti `in_features` menjadi 1 dan gunakan `nn.L1Loss` untuk regresi, lalu model bisa belajar garis lurus.
- Tensor di GPU harus dipanggil `.cpu()` sebelum diplot dengan `matplotlib`.
- Model dengan layer linear mampu belajar data linear, tetapi tidak data melingkar.
