# Training Loop Multiclass

## Learning objectives

- Menulis training dan testing loop untuk model multiclass.
- Mengenali dan memperbaiki error tipe data (`dtype`) dan bentuk (shape).
- Memahami mengapa label `CrossEntropyLoss` harus bertipe `torch.long`.

Langkahnya sama dengan loop sebelumnya. Bedanya: logit diubah dengan **softmax** lalu **argmax**, dan loss-nya
`CrossEntropyLoss`.

!!! info "Tentang output"
    Output di halaman ini berasal dari menjalankan "Kode lengkap" di bagian bawah, memakai GPU dan PyTorch 2.15.
    Angka acak (bobot, logit, loss, akurasi) bisa sedikit berbeda di lingkunganmu.

## Kodenya

```python
torch.manual_seed(42)
torch.cuda.manual_seed(42)

epochs = 100

# Pindahkan data ke device target
X_blob_train, y_blob_train = X_blob_train.to(device), y_blob_train.to(device)
X_blob_test, y_blob_test = X_blob_test.to(device), y_blob_test.to(device)

for epoch in range(epochs):
    ### Training
    model_4.train()

    # 1. Forward pass
    y_logits = model_4(X_blob_train)
    y_pred = torch.softmax(y_logits, dim=1).argmax(dim=1)

    # 2. Loss dan akurasi
    loss = loss_fn(y_logits, y_blob_train)   # CrossEntropyLoss meminta logit
    acc = accuracy_fn(y_true=y_blob_train, y_pred=y_pred)

    # 3. Zero grad
    optimizer.zero_grad()

    # 4. Backpropagation
    loss.backward()

    # 5. Optimizer step
    optimizer.step()

    ### Testing
    model_4.eval()
    with torch.inference_mode():
        test_logits = model_4(X_blob_test)
        test_pred = torch.softmax(test_logits, dim=1).argmax(dim=1)

        test_loss = loss_fn(test_logits, y_blob_test)
        test_acc = accuracy_fn(y_true=y_blob_test, y_pred=test_pred)

    # Cetak setiap 10 epoch
    if epoch % 10 == 0:
        print(f"Epoch: {epoch} | Loss: {loss:.4f}, Acc: {acc:.2f}% | Test loss: {test_loss:.4f}, Test acc: {test_acc:.2f}%")
```

```text title="Output"
Epoch: 0 | Loss: 1.0432, Acc: 65.50% | Test loss: 0.5786, Test acc: 95.50%
Epoch: 10 | Loss: 0.1440, Acc: 99.12% | Test loss: 0.1304, Test acc: 99.00%
Epoch: 20 | Loss: 0.0806, Acc: 99.12% | Test loss: 0.0722, Test acc: 99.50%
Epoch: 30 | Loss: 0.0592, Acc: 99.12% | Test loss: 0.0513, Test acc: 99.50%
Epoch: 40 | Loss: 0.0489, Acc: 99.00% | Test loss: 0.0410, Test acc: 99.50%
Epoch: 50 | Loss: 0.0429, Acc: 99.00% | Test loss: 0.0349, Test acc: 99.50%
Epoch: 60 | Loss: 0.0391, Acc: 99.00% | Test loss: 0.0308, Test acc: 99.50%
Epoch: 70 | Loss: 0.0364, Acc: 99.00% | Test loss: 0.0280, Test acc: 99.50%
Epoch: 80 | Loss: 0.0345, Acc: 99.00% | Test loss: 0.0259, Test acc: 99.50%
Epoch: 90 | Loss: 0.0330, Acc: 99.12% | Test loss: 0.0242, Test acc: 99.50%
```

Catatan:

- `model.eval()` mematikan hal-hal yang tidak dibutuhkan saat evaluasi, seperti *dropout* dan *batch norm*
  (lihat dokumentasi `torch.nn` untuk kedua layer itu). `inference_mode()` mematikan pelacakan gradien agar kode
  secepat mungkin, karena saat membuat prediksi kita hanya memakai parameter yang sudah dipelajari.
- Trik: `argmax` langsung pada logit sebenarnya memberi hasil serupa, karena softmax tidak mengubah urutan nilai.
  Softmax tetap dipakai di sini karena lazim terlihat di praktik.
- `CrossEntropyLoss` menerima logit (bukan probabilitas), lalu membandingkannya dengan label kelas.
- Nilai loss dan akurasi tiap epoch bisa berbeda di lingkunganmu. Yang penting: loss turun dan akurasi naik.

## Dua error yang umum

Di sini kita bertemu dua masalah paling umum di deep learning: tipe data dan bentuk.

### 1. Error tipe data

```text
RuntimeError: "nll_loss_forward_reduce_cuda_kernel_2d_index" not implemented for 'Float'
```

Pesan panjang itu memuat kata `Float`. Setiap kali error menyebut `float` atau `int`, curigai tipe data salah. Penyebabnya
ada di bagian pembuatan data: label `y_blob` awalnya diubah menjadi `float`, yang biasanya tidak masalah di PyTorch, tetapi
tidak untuk `CrossEntropyLoss`. Labelnya harus **indeks kelas bertipe bilangan bulat**: `torch.LongTensor` (integer
64-bit bertanda). Perbaikannya:

```python
y_blob = torch.from_numpy(y_blob).type(torch.LongTensor)
```

Petunjuk ada di dokumentasi `CrossEntropyLoss`: performanya lebih baik jika target berisi indeks kelas, dan contoh kodenya
memakai `dtype=torch.long`. Sering kali jawabannya ada tetapi agak terkubur. Jika ragu, jalankan kodenya, baca error, cari,
dan coba lagi.

Setelah mengubah kode pembuatan data, jalankan ulang semua sel dari sana. (Karena itu sub-bab "Data Multiclass" memakai
`LongTensor` sejak awal.)

### 2. Error bentuk

```text
ValueError: Expected input batch_size (200) to match target batch_size (800)
```

Ukuran 200 (data uji) bercampur dengan 800 (data latih). Cetak `.shape` dari `test_logits` dan `y_blob_test` untuk
menyelidikinya. Penyebabnya di sini: variabel label uji tertimpa oleh nilai lain, dan ada variabel yang salah ketik
(`test_preds` dan `test_pred`). Setelah memperbaiki kode, tetapkan ulang variabelnya dari sel pembuatan data.

## Hasil

Loss turun dan akurasi naik pada training dan testing, jadi model multiclass kita belajar. Pemecahan masalah dilakukan
dengan eksperimen: jalankan kode, lihat error, cari di internet atau dokumentasi, lalu coba lagi. Grafik loss dan akurasi serta evaluasi
visual ada di sub-bab berikutnya.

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

def accuracy_fn(y_true, y_pred):
    correct = torch.eq(y_true, y_pred).sum().item()
    acc = (correct / len(y_pred)) * 100
    return acc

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

# Loss function untuk klasifikasi multiclass
loss_fn = nn.CrossEntropyLoss()

# Optimizer untuk klasifikasi multiclass
optimizer = torch.optim.SGD(params=model_4.parameters(),
                            lr=0.1)

torch.manual_seed(42)
torch.cuda.manual_seed(42)

epochs = 100

# Pindahkan data ke device target
X_blob_train, y_blob_train = X_blob_train.to(device), y_blob_train.to(device)
X_blob_test, y_blob_test = X_blob_test.to(device), y_blob_test.to(device)

for epoch in range(epochs):
    ### Training
    model_4.train()

    # 1. Forward pass
    y_logits = model_4(X_blob_train)
    y_pred = torch.softmax(y_logits, dim=1).argmax(dim=1)

    # 2. Loss dan akurasi
    loss = loss_fn(y_logits, y_blob_train)   # CrossEntropyLoss meminta logit
    acc = accuracy_fn(y_true=y_blob_train, y_pred=y_pred)

    # 3. Zero grad
    optimizer.zero_grad()

    # 4. Backpropagation
    loss.backward()

    # 5. Optimizer step
    optimizer.step()

    ### Testing
    model_4.eval()
    with torch.inference_mode():
        test_logits = model_4(X_blob_test)
        test_pred = torch.softmax(test_logits, dim=1).argmax(dim=1)

        test_loss = loss_fn(test_logits, y_blob_test)
        test_acc = accuracy_fn(y_true=y_blob_test, y_pred=test_pred)

    # Cetak setiap 10 epoch
    if epoch % 10 == 0:
        print(f"Epoch: {epoch} | Loss: {loss:.4f}, Acc: {acc:.2f}% | Test loss: {test_loss:.4f}, Test acc: {test_acc:.2f}%")
```

## Ringkasan

- Forward pass: logit, lalu `softmax`, lalu `argmax`. Loss memakai logit.
- Label `CrossEntropyLoss` harus `torch.long`.
- Error `dtype` dan shape sangat umum. Selidiki dengan `.dtype`, `.shape`, dan `.device`.
