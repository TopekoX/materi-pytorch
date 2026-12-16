# Melatih Model Non-Linear

## Learning objectives

- Melihat pengaruh learning rate dan ReLU di TensorFlow Playground.
- Melatih `model_3` dengan loss dan optimizer yang sama.
- Memperbaiki error bentuk (shape) dengan `squeeze()`.

!!! info "Tentang output"
    Output di halaman ini berasal dari menjalankan "Kode lengkap" di bagian bawah, memakai GPU dan PyTorch 2.15.
    Angka acak (bobot, logit, loss, akurasi) bisa sedikit berbeda di lingkunganmu.

## TensorFlow Playground

Di Playground, dengan dua hidden layer (lima neuron), learning rate 0.1, dan aktivasi diganti dari linear ke ReLU,
loss pada data latih dan uji turun mendekati nol dengan cepat. Dengan aktivasi linear, loss tidak turun.

Learning rate juga bisa dilihat pengaruhnya: makin kecil, makin lambat model belajar. Makin besar (dalam batas wajar), makin
cepat loss turun. Ini cara visual yang baik untuk memahami learning rate. Seperti kata pepatah di sini, tidak ada
yang lebih indah di dunia machine learning daripada melihat kurva loss turun.

Inti dari jaringan saraf tiruan: kombinasi besar fungsi linear (garis lurus) dan non-linear (bukan garis lurus) yang bisa
menemukan pola pada data. Ini berlaku juga untuk dataset dan model yang lebih besar.

## Loss function dan optimizer

Ini masalah klasifikasi biner (titik biru atau merah) dengan keluaran logit, jadi tetap `BCEWithLogitsLoss`.
Contoh masalah klasifikasi biner lain: email spam atau bukan, transaksi kartu kredit penipuan atau bukan, dan klaim
asuransi kecelakaan apakah pengaju salah atau tidak.

```python
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model_3.parameters(), lr=0.1)
```

## Training loop

```python
torch.manual_seed(42)
torch.cuda.manual_seed(42)

X_train, y_train = X_train.to(device), y_train.to(device)
X_test, y_test = X_test.to(device), y_test.to(device)

epochs = 1000

for epoch in range(epochs):
    ### Training
    model_3.train()

    # 1. Forward pass
    y_logits = model_3(X_train).squeeze()
    y_pred = torch.round(torch.sigmoid(y_logits))  # logit -> probabilitas -> label

    # 2. Hitung loss dan akurasi
    loss = loss_fn(y_logits, y_train)   # BCEWithLogitsLoss meminta logit
    acc = accuracy_fn(y_true=y_train, y_pred=y_pred)

    # 3. Zero grad
    optimizer.zero_grad()

    # 4. Backpropagation
    loss.backward()

    # 5. Optimizer step
    optimizer.step()

    ### Testing
    model_3.eval()
    with torch.inference_mode():
        test_logits = model_3(X_test).squeeze()
        test_pred = torch.round(torch.sigmoid(test_logits))
        test_loss = loss_fn(test_logits, y_test)
        test_acc = accuracy_fn(y_true=y_test, y_pred=test_pred)

    # Cetak setiap 100 epoch
    if epoch % 100 == 0:
        print(f"Epoch: {epoch} | Loss: {loss:.4f}, Accuracy: {acc:.2f}% | Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.2f}%")
```

```text title="Output"
Epoch: 0 | Loss: 0.6929, Accuracy: 50.00% | Test Loss: 0.6932, Test Accuracy: 50.00%
Epoch: 100 | Loss: 0.6912, Accuracy: 52.88% | Test Loss: 0.6910, Test Accuracy: 52.50%
Epoch: 200 | Loss: 0.6898, Accuracy: 53.37% | Test Loss: 0.6894, Test Accuracy: 55.00%
Epoch: 300 | Loss: 0.6879, Accuracy: 53.00% | Test Loss: 0.6872, Test Accuracy: 56.00%
Epoch: 400 | Loss: 0.6852, Accuracy: 52.75% | Test Loss: 0.6841, Test Accuracy: 56.50%
Epoch: 500 | Loss: 0.6810, Accuracy: 52.75% | Test Loss: 0.6794, Test Accuracy: 56.50%
Epoch: 600 | Loss: 0.6751, Accuracy: 54.50% | Test Loss: 0.6729, Test Accuracy: 56.00%
Epoch: 700 | Loss: 0.6666, Accuracy: 58.38% | Test Loss: 0.6632, Test Accuracy: 59.00%
Epoch: 800 | Loss: 0.6516, Accuracy: 64.00% | Test Loss: 0.6476, Test Accuracy: 67.50%
Epoch: 900 | Loss: 0.6236, Accuracy: 74.00% | Test Loss: 0.6215, Test Accuracy: 79.00%
```

Angka persis berbeda di tiap lingkungan karena sifat acak machine learning (SGD pun berarti *stochastic*, yaitu acak).
Arah perubahan yang penting: loss turun dan akurasi naik.

## Error bentuk yang umum

Jika `.squeeze()` dilupakan pada bagian testing, muncul error mirip:

```
ValueError: Target size (torch.Size([200])) must be the same as input size (torch.Size([200, 1]))
```

Ini masalah bentuk, salah satu masalah paling umum di deep learning. Logit uji berbentuk `[200, 1]`, sedangkan label
`[200]`. Perbaikannya: `squeeze()` untuk membuang dimensi tambahan. Saat debugging, cetak `.shape` dari kedua tensor.

Setelah diperbaiki, akurasi naik. Belum sempurna (idealnya mendekati 100% dan loss lebih rendah), tetapi modelnya jelas
lebih baik. Bedanya hanya dua ReLU: model kini punya kemampuan memakai garis lurus **dan** garis tidak lurus,
sehingga bisa menarik garis yang memisahkan lingkaran.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan. `torch.manual_seed(42)` ditambahkan
sebelum model dibuat agar hasilnya bisa diulang.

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

import torch
from torch import nn

# Siapkan kode device agnostic
device = "cuda" if torch.cuda.is_available() else "cpu"
device

def accuracy_fn(y_true, y_pred):
    correct = torch.eq(y_true, y_pred).sum().item()
    acc = (correct / len(y_pred)) * 100
    return acc

torch.manual_seed(42)
torch.cuda.manual_seed(42)

from torch import nn

class CircleModelV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_1 = nn.Linear(in_features=2, out_features=10)
        self.layer_2 = nn.Linear(in_features=10, out_features=10)
        self.layer_3 = nn.Linear(in_features=10, out_features=1)
        self.relu = nn.ReLU()  # fungsi aktivasi non-linear

    def forward(self, x):
        # ReLU diletakkan di antara setiap layer
        return self.layer_3(self.relu(self.layer_2(self.relu(self.layer_1(x)))))

model_3 = CircleModelV2().to(device)
model_3

loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model_3.parameters(), lr=0.1)

torch.manual_seed(42)
torch.cuda.manual_seed(42)

X_train, y_train = X_train.to(device), y_train.to(device)
X_test, y_test = X_test.to(device), y_test.to(device)

epochs = 1000

for epoch in range(epochs):
    ### Training
    model_3.train()

    # 1. Forward pass
    y_logits = model_3(X_train).squeeze()
    y_pred = torch.round(torch.sigmoid(y_logits))  # logit -> probabilitas -> label

    # 2. Hitung loss dan akurasi
    loss = loss_fn(y_logits, y_train)   # BCEWithLogitsLoss meminta logit
    acc = accuracy_fn(y_true=y_train, y_pred=y_pred)

    # 3. Zero grad
    optimizer.zero_grad()

    # 4. Backpropagation
    loss.backward()

    # 5. Optimizer step
    optimizer.step()

    ### Testing
    model_3.eval()
    with torch.inference_mode():
        test_logits = model_3(X_test).squeeze()
        test_pred = torch.round(torch.sigmoid(test_logits))
        test_loss = loss_fn(test_logits, y_test)
        test_acc = accuracy_fn(y_true=y_test, y_pred=test_pred)

    # Cetak setiap 100 epoch
    if epoch % 100 == 0:
        print(f"Epoch: {epoch} | Loss: {loss:.4f}, Accuracy: {acc:.2f}% | Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.2f}%")
```

## Ringkasan

- Dengan ReLU di antara layer, loss turun dan akurasi naik pada data lingkaran.
- Loss dan optimizer sama seperti sebelumnya: `BCEWithLogitsLoss` dan SGD dengan lr 0.1.
- Error `Target size must be the same as input size` biasanya berarti lupa `squeeze()`.
