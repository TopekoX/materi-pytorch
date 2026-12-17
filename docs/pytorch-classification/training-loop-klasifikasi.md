# Training Loop Klasifikasi

## Learning objectives

- Menulis training dan testing loop untuk model klasifikasi.
- Memahami perbedaan `BCELoss` dan `BCEWithLogitsLoss` pada input loss.
- Menghitung loss dan akurasi sekaligus saat training.

Langkah training loop sama seperti di bab PyTorch Workflow: forward pass, hitung loss, `zero_grad`, `loss.backward()`,
`optimizer.step()`. Bedanya ada di forward pass dan input ke loss function, karena keluaran modelnya logit.

![Training loop klasifikasi biner: X_train masuk model_0 menjadi logit, lalu probabilitas dan label; logit dipakai menghitung loss, label dipakai menghitung akurasi, kemudian gradien dinolkan, backpropagation, dan optimizer memperbarui bobot](../assets/images/classification-training-loop.svg)

!!! info "Tentang output"
    Output di halaman ini berasal dari menjalankan "Kode lengkap" di bagian bawah, memakai GPU dan PyTorch 2.15.
    Angka acak (bobot, logit, loss, akurasi) bisa sedikit berbeda di lingkunganmu.

## Reproducibility

Selain `torch.manual_seed`, ada seed khusus untuk operasi di GPU, yaitu `torch.cuda.manual_seed`. Keduanya
dipakai agar angka sebisa mungkin bisa diulang. Meski begitu, angka persis di layarmu mungkin sedikit berbeda dari yang
di sini. Arah perubahan lebih penting daripada angka yang sama persis.

## Kodenya

```python
torch.manual_seed(42)
torch.cuda.manual_seed(42)

epochs = 100

# Pindahkan data ke device target
X_train, y_train = X_train.to(device), y_train.to(device)
X_test, y_test = X_test.to(device), y_test.to(device)

for epoch in range(epochs):
    ### Training
    model_0.train()

    # 1. Forward pass: logit -> probabilitas -> label
    y_logits = model_0(X_train).squeeze()
    y_pred = torch.round(torch.sigmoid(y_logits))

    # 2. Hitung loss dan akurasi
    loss = loss_fn(y_logits, y_train)   # BCEWithLogitsLoss meminta logit
    acc = accuracy_fn(y_true=y_train,
                      y_pred=y_pred)

    # 3. Nolkan gradien optimizer
    optimizer.zero_grad()

    # 4. Backpropagation
    loss.backward()

    # 5. Langkah optimizer (gradient descent)
    optimizer.step()

    ### Testing
    model_0.eval()
    with torch.inference_mode():
        # 1. Forward pass
        test_logits = model_0(X_test).squeeze()
        test_pred = torch.round(torch.sigmoid(test_logits))

        # 2. Hitung test loss dan akurasi
        test_loss = loss_fn(test_logits, y_test)
        test_acc = accuracy_fn(y_true=y_test,
                               y_pred=test_pred)

    # Cetak setiap 10 epoch
    if epoch % 10 == 0:
        print(f"Epoch: {epoch} | Loss: {loss:.5f}, Acc: {acc:.2f}% | Test loss: {test_loss:.5f}, Test acc: {test_acc:.2f}%")
```

```text title="Output"
Epoch: 0 | Loss: 0.69569, Acc: 50.00% | Test loss: 0.69721, Test acc: 50.00%
Epoch: 10 | Loss: 0.69403, Acc: 50.00% | Test loss: 0.69615, Test acc: 50.00%
Epoch: 20 | Loss: 0.69343, Acc: 46.00% | Test loss: 0.69585, Test acc: 48.50%
Epoch: 30 | Loss: 0.69321, Acc: 49.00% | Test loss: 0.69577, Test acc: 47.50%
Epoch: 40 | Loss: 0.69312, Acc: 49.50% | Test loss: 0.69573, Test acc: 46.50%
Epoch: 50 | Loss: 0.69308, Acc: 50.38% | Test loss: 0.69569, Test acc: 46.50%
Epoch: 60 | Loss: 0.69306, Acc: 50.50% | Test loss: 0.69564, Test acc: 46.50%
Epoch: 70 | Loss: 0.69305, Acc: 50.50% | Test loss: 0.69559, Test acc: 46.50%
Epoch: 80 | Loss: 0.69304, Acc: 50.75% | Test loss: 0.69553, Test acc: 46.50%
Epoch: 90 | Loss: 0.69303, Acc: 50.38% | Test loss: 0.69547, Test acc: 46.50%
```

Bagian yang berbeda dari [training loop regresi](../pytorch-workflow/training-loop.md) di bab PyTorch Workflow:

- `squeeze()` membuang dimensi tambahan dari keluaran model (`[800, 1]` menjadi `[800]`) agar bentuknya sama dengan label.
- Pada forward pass kita membuat **logit**, lalu ke probabilitas dengan `torch.sigmoid`, lalu ke label dengan `torch.round`.
  Bisa dilakukan sekaligus, tetapi kita pisah agar jelas.
- Menghitung **akurasi** di samping loss. Akurasi cukup fungsi Python biasa yang kita masukkan ke loop, sama seperti loss
  function di belakang layar. Menampilkan beberapa metrik sekaligus membantu.

??? example "Contoh kode: training loop regresi vs klasifikasi"
    Training loop regresi (bab PyTorch Workflow):

    ```python
    # 1. Forward pass: keluaran model langsung menjadi prediksi
    y_pred = model_0(X_train)

    # 2. Hitung loss
    loss = loss_fn(y_pred, y_train)

    # 3 sampai 5
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    ```

    Training loop klasifikasi (halaman ini):

    ```python
    # 1. Forward pass: logit -> probabilitas -> label
    y_logits = model_0(X_train).squeeze()
    y_pred = torch.round(torch.sigmoid(y_logits))

    # 2. Hitung loss (memakai logit) dan akurasi (memakai label)
    loss = loss_fn(y_logits, y_train)
    acc = accuracy_fn(y_true=y_train, y_pred=y_pred)

    # 3 sampai 5 (tidak berubah)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    ```

## Urutan argumen

- Loss function PyTorch: **prediksi dulu, baru label** (`loss_fn(y_logits, y_train)`). Urutannya penting.
- Fungsi akurasi buatan kita: `y_true` dulu, baru `y_pred`. Urutan ini mengikuti `accuracy_score` di Scikit-Learn.

## `BCELoss` vs `BCEWithLogitsLoss`

| Loss | Input yang diminta |
| --- | --- |
| `nn.BCEWithLogitsLoss` | **Logit** mentah dari model |
| `nn.BCELoss` | **Probabilitas prediksi**, jadi logit harus dilewatkan `torch.sigmoid` lebih dulu |

Jadi jika memakai `nn.BCELoss`, kodenya menjadi `loss_fn(torch.sigmoid(y_logits), y_train)`. Jika kamu menemukan
kode PyTorch yang memanggil `torch.sigmoid` sebelum loss, atau mendapat error karena input ke loss tidak sesuai harapan,
periksa dulu jenis loss yang dipakai. Kita tetap memakai `BCEWithLogitsLoss` karena lebih stabil secara numerik.

Untuk testing: `model.eval()` mematikan pengaturan yang tidak dibutuhkan saat evaluasi, dan `inference_mode()`
mematikan pelacakan gradien.

## Cek GPU

Jika notebook terputus, jalankan ulang sel-sel di atas dengan **Run before**. Pengaturan runtime GPU biasanya tersimpan
bersama notebook. Untuk memeriksanya, jalankan `device` dan `!nvidia-smi`. Hasil `nvidia-smi` bergantung pada lingkunganmu.

Sub-bab berikutnya menjalankan loop ini dan melihat apa yang terjadi.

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

torch.manual_seed(42)
torch.cuda.manual_seed(42)

epochs = 100

# Pindahkan data ke device target
X_train, y_train = X_train.to(device), y_train.to(device)
X_test, y_test = X_test.to(device), y_test.to(device)

for epoch in range(epochs):
    ### Training
    model_0.train()

    # 1. Forward pass: logit -> probabilitas -> label
    y_logits = model_0(X_train).squeeze()
    y_pred = torch.round(torch.sigmoid(y_logits))

    # 2. Hitung loss dan akurasi
    loss = loss_fn(y_logits, y_train)   # BCEWithLogitsLoss meminta logit
    acc = accuracy_fn(y_true=y_train,
                      y_pred=y_pred)

    # 3. Nolkan gradien optimizer
    optimizer.zero_grad()

    # 4. Backpropagation
    loss.backward()

    # 5. Langkah optimizer (gradient descent)
    optimizer.step()

    ### Testing
    model_0.eval()
    with torch.inference_mode():
        # 1. Forward pass
        test_logits = model_0(X_test).squeeze()
        test_pred = torch.round(torch.sigmoid(test_logits))

        # 2. Hitung test loss dan akurasi
        test_loss = loss_fn(test_logits, y_test)
        test_acc = accuracy_fn(y_true=y_test,
                               y_pred=test_pred)

    # Cetak setiap 10 epoch
    if epoch % 10 == 0:
        print(f"Epoch: {epoch} | Loss: {loss:.5f}, Acc: {acc:.2f}% | Test loss: {test_loss:.5f}, Test acc: {test_acc:.2f}%")
```

## Ringkasan

- Forward pass menghasilkan logit, lalu probabilitas (`torch.sigmoid`), lalu label (`torch.round`).
- `BCEWithLogitsLoss` meminta logit, `BCELoss` meminta probabilitas.
- Hitung loss dan akurasi bersamaan, lalu cetak setiap 10 epoch.
- Loss function PyTorch memakai urutan prediksi lalu label.
