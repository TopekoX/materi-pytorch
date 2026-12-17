# Evaluasi Multiclass

## Learning objectives

- Membuat prediksi dari model multiclass yang sudah dilatih.
- Memvisualisasikan decision boundary multiclass.
- Memahami data yang *linearly separable* dan mengapa non-linearitas tetap berguna.

## Membuat prediksi

```python
model_4.eval()
with torch.inference_mode():
    y_logits = model_4(X_blob_test)

# Logit -> probabilitas prediksi
y_pred_probs = torch.softmax(y_logits, dim=1)

# Probabilitas -> label prediksi
y_preds = torch.argmax(y_pred_probs, dim=1)

y_preds[:10], y_blob_test[:10]
```

```text title="Output"
(tensor([1, 3, 2, 1, 0, 3, 2, 0, 2, 0], device='cuda:0'), tensor([1, 3, 2, 1, 0, 3, 2, 0, 2, 0], device='cuda:0'))
```

Indeks dengan nilai terbesar pada `y_pred_probs` adalah kelas prediksi. `torch.argmax(y_pred_probs, dim=1)` dan
`y_pred_probs.argmax(dim=1)` sama saja. Sekarang bentuknya sama dengan `y_blob_test`, jadi bisa dibandingkan. Sebagian besar
prediksi sudah cocok dengan label.

## Visualisasi

```python
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.title("Train")
plot_decision_boundary(model_4, X_blob_train, y_blob_train)
plt.subplot(1, 2, 2)
plt.title("Test")
plot_decision_boundary(model_4, X_blob_test, y_blob_test)
```

![Decision boundary empat kelas](../assets/images/output-evaluasi-multiclass-1.png)

Model memisahkan data hampir sempurna. Beberapa titik sulit karena berada di tengah kelompok lain, jadi wajar bila tidak
sempurna.

## Apakah butuh non-linearitas?

Pertanyaan sebelumnya: bisakah data ini dipisahkan tanpa fungsi non-linear? Coba: komentari `nn.ReLU()` dari model (di
`BlobModel` tadi sudah disiapkan sebagai komentar), buat ulang `model_4`, dan jalankan ulang semua sel (training dan plot).

Hasilnya model **tetap bekerja**. Garis pemisahnya lebih lurus. Itu karena data ini **linearly separable**: cukup
digambar dengan garis lurus. Silakan bandingkan metriknya dengan model ber-ReLU.

Tetapi sebagian besar data di dunia nyata membutuhkan fungsi linear **dan** non-linear, seperti data lingkaran tadi.
Bayangkan model pengenal makanan dari foto: sulit dilakukan hanya dengan garis lurus. Karena PyTorch membuat penambahan
non-linearitas begitu mudah, sebaiknya tetap disertakan. Jika datanya tidak membutuhkan, model tetap baik; jika
membutuhkan, model bisa memakainya. Itulah keindahan jaringan saraf: ia sendiri yang menentukan angka-angka yang paling
mewakili data.

Dengan ini seluruh alur kerja klasifikasi sudah dilalui, dari biner sampai multiclass. Evaluasi model sama pentingnya
dengan membangunnya, jadi sub-bab berikutnya membahas beberapa metrik klasifikasi lain.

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

model_4.eval()
with torch.inference_mode():
    y_logits = model_4(X_blob_test)

# Logit -> probabilitas prediksi
y_pred_probs = torch.softmax(y_logits, dim=1)

# Probabilitas -> label prediksi
y_preds = torch.argmax(y_pred_probs, dim=1)

y_preds[:10], y_blob_test[:10]

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.title("Train")
plot_decision_boundary(model_4, X_blob_train, y_blob_train)
plt.subplot(1, 2, 2)
plt.title("Test")
plot_decision_boundary(model_4, X_blob_test, y_blob_test)
plt.show()
```

## Ringkasan

- Prediksi multiclass: `softmax` lalu `argmax`.
- Data multiclass kita *linearly separable*, jadi model tanpa ReLU pun berhasil.
- Data nyata umumnya butuh non-linearitas, maka ReLU sebaiknya tetap ada.
