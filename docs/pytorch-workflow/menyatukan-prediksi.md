# Menyatukan (4): Prediksi

## Learning objectives

- Membuat prediksi dengan model terlatih di device target.
- Memahami error saat mengubah tensor GPU menjadi NumPy.
- Memplot prediksi dengan memindahkan tensor ke CPU.

Loss yang turun dan parameter yang mendekati nilai ideal itu bagus. Namun yang paling kita pedulikan adalah
bagaimana prediksinya. Mari buat prediksi dan plot.

## Membuat prediksi

Setiap kali membuat prediksi (*inference*), model dalam mode evaluasi. Setiap kali training, mode training.

```python
# Mode evaluasi
model_1.eval()

# Prediksi pada data uji
with torch.inference_mode():
    y_preds = model_1(X_test)

y_preds
```

```text title="Output"
tensor([[0.8600],
        [0.8739],
        [0.8878],
        [0.9018],
        [0.9157],
        [0.9296],
        [0.9436],
        [0.9575],
        [0.9714],
        [0.9854]], device='cuda:0')
```

Tensor hasilnya menampilkan `device='cuda:0'` jika kamu memakai GPU. Penyebabnya, model dan data uji sudah dipindahkan
ke device target, jadi prediksinya juga ada di sana. Nilai prediksinya bergantung pada hasil training.

## Error saat plot

Kalau langsung memakai `plot_predictions`:

```python
plot_predictions(predictions=y_preds)
```

kamu akan mendapat error saat GPU dipakai:

```
TypeError: can't convert cuda:0 device type tensor to numpy.
```

Penyebabnya: `plot_predictions` memakai `matplotlib`, dan `matplotlib` bekerja dengan **NumPy**, bukan PyTorch.
NumPy berbasis CPU, sedangkan prediksi kita ada di GPU. Pesan error-nya memberi petunjuk: panggil `Tensor.cpu()` untuk
menyalin tensor ke memori host terlebih dulu.

```python
plot_predictions(predictions=y_preds.cpu())
```

![Prediksi model_1 setelah training](../assets/images/plot-prediksi-v2.svg)

Sekarang titik merah (prediksi) hampir persis menimpa titik hijau (data uji). Angka persisnya mungkin sedikit
berbeda di tempatmu, tetapi arahnya seharusnya sama: titik merah menimpa titik hijau, atau meleset sedikit saja.

Berkat backpropagation dan gradient descent, parameter acak model telah bergeser sampai sedekat mungkin dengan parameter
ideal. Prediksinya pun sangat baik.

## Tantangan

Kita belum selesai. Bagaimana jika notebook terputus sekarang? Model hilang. Karena itu langkah berikutnya adalah
menyimpan dan memuat model terlatih. Coba kerjakan sendiri dulu dengan melihat kembali sub-bab Simpan Model dan Muat
Model: simpan `state_dict` dari `model_1` lalu muat kembali.

## Kode lengkap

Berikut kode dari awal sampai plot prediksi, dalam satu blok yang bisa dijalankan dari sel kosong.
Isinya kode sub-bab Menyatukan (3) ditambah fungsi `plot_predictions` dan prediksi.

```python
import torch
from torch import nn
import matplotlib.pyplot as plt

# Kode device agnostic
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Data: garis lurus dari parameter yang diketahui
weight = 0.7
bias = 0.3
X = torch.arange(0, 1, 0.02).unsqueeze(dim=1)  # features
y = weight * X + bias                          # labels

# Bagi data: 80% training, 20% test
train_split = int(0.8 * len(X))
X_train, y_train = X[:train_split], y[:train_split]
X_test, y_test = X[train_split:], y[train_split:]

# Fungsi visualisasi. Didefinisikan selagi data masih di CPU,
# karena nilai bawaan argumennya memakai data tersebut.
def plot_predictions(train_data=X_train,
                     train_labels=y_train,
                     test_data=X_test,
                     test_labels=y_test,
                     predictions=None):
    """
    Plots training data, test data and compares predictions.
    """
    plt.figure(figsize=(10, 7))
    plt.scatter(train_data, train_labels, c="b", s=4, label="Training data")
    plt.scatter(test_data, test_labels, c="g", s=4, label="Testing data")
    if predictions is not None:
        plt.scatter(test_data, predictions, c="r", s=4, label="Predictions")
    plt.legend(prop={"size": 14})

# Model regresi linear dengan nn.Linear
class LinearRegressionModelV2(nn.Module):
    def __init__(self):
        super().__init__()
        # Pakai nn.Linear() untuk membuat parameter model
        self.linear_layer = nn.Linear(in_features=1,
                                      out_features=1)

    # Forward: melewatkan data ke linear layer
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_layer(x)

# Atur seed dan buat instance
torch.manual_seed(42)
model_1 = LinearRegressionModelV2()

# Pindahkan model ke device target
model_1.to(device)

# Loss function dan optimizer
loss_fn = nn.L1Loss()  # sama dengan MAE
optimizer = torch.optim.SGD(params=model_1.parameters(), lr=0.01)

torch.manual_seed(42)
epochs = 200

# Data ke device target
X_train = X_train.to(device)
X_test = X_test.to(device)
y_train = y_train.to(device)
y_test = y_test.to(device)

for epoch in range(epochs):
    ### Training
    model_1.train()
    y_pred = model_1(X_train)          # 1. Forward pass
    loss = loss_fn(y_pred, y_train)    # 2. Hitung loss
    optimizer.zero_grad()              # 3. Nolkan gradien optimizer
    loss.backward()                    # 4. Backpropagation
    optimizer.step()                   # 5. Langkah optimizer

    ### Testing
    model_1.eval()
    with torch.inference_mode():
        test_pred = model_1(X_test)
        test_loss = loss_fn(test_pred, y_test)

    # Cetak setiap 10 epoch
    if epoch % 10 == 0:
        print(f"Epoch: {epoch} | Loss: {loss} | Test loss: {test_loss}")

# Prediksi pada data uji dengan mode evaluasi
model_1.eval()
with torch.inference_mode():
    y_preds = model_1(X_test)

# matplotlib memakai NumPy (CPU), jadi pindahkan prediksi ke CPU
plot_predictions(predictions=y_preds.cpu())
```

Plot yang dihasilkan menampilkan titik merah yang hampir menimpa titik hijau.

## Ringkasan

- Gunakan `model.eval()` dan `torch.inference_mode()` untuk prediksi.
- Prediksi berada di device yang sama dengan model dan data.
- `matplotlib` memakai NumPy yang berbasis CPU, jadi panggil `.cpu()` sebelum memplot tensor dari GPU.
- Prediksi `model_1` hampir menimpa data uji.
