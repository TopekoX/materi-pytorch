# Menyatukan (5): Simpan dan Muat

## Learning objectives

- Menyimpan dan memuat `state_dict` dari model `nn.Linear`.
- Memindahkan model yang dimuat ke device target.
- Memastikan prediksi model yang dimuat sama dengan model asli.

Langkah terakhir adalah menyimpan model terlatih agar hasilnya tidak hilang, lalu memuatnya kembali.

## Simpan

```python
from pathlib import Path

# 1. Buat folder models (aman jika sudah ada)
MODEL_PATH = Path("models")
MODEL_PATH.mkdir(parents=True, exist_ok=True)

# 2. Buat path penyimpanan
MODEL_NAME = "01_pytorch_workflow_model_1.pth"
MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME

# 3. Simpan state_dict model
print(f"Saving model to: {MODEL_SAVE_PATH}")
torch.save(obj=model_1.state_dict(), f=MODEL_SAVE_PATH)
```

```text title="Output"
Saving model to: models/01_pytorch_workflow_model_1.pth
```

`state_dict` yang disimpan berisi parameter hasil training. Sekarang folder `models` berisi dua model tersimpan:
`model_0` dari sub-bab sebelumnya dan `model_1` ini.

Nama file ditulis dengan huruf besar pada `MODEL_PATH`, `MODEL_NAME`, dan `MODEL_SAVE_PATH` karena konstanta dan
hyperparameter sering ditulis demikian. Itu hanya kebiasaan penamaan.

## Muat

Class model sekarang adalah `LinearRegressionModelV2`, yang memakai `nn.Linear` (bukan versi pertama yang
mendefinisikan parameter secara eksplisit). Buat instance baru, lalu muat `state_dict`:

```python
# Instance baru
loaded_model_1 = LinearRegressionModelV2()

# Muat state_dict yang tersimpan
loaded_model_1.load_state_dict(torch.load(f=MODEL_SAVE_PATH))

# Pindahkan ke device target
loaded_model_1.to(device)
```

```text title="Output"
LinearRegressionModelV2(
  (linear_layer): Linear(in_features=1, out_features=1, bias=True)
)
```

Karena semua komputasi memakai kode device agnostic, model yang dimuat juga harus dipindahkan ke `device`. Periksa
`loaded_model_1.state_dict()`: nilainya sama dengan `model_1` yang dilatih tadi.

## Bandingkan prediksi

```python
loaded_model_1.eval()
with torch.inference_mode():
    loaded_model_1_preds = loaded_model_1(X_test)

y_preds == loaded_model_1_preds
```

```text title="Output"
tensor([[True],
        [True],
        [True],
        [True],
        [True],
        [True],
        [True],
        [True],
        [True],
        [True]])
```

Semua `True`: prediksi model yang dimuat sama dengan model yang dilatih (pada device yang sama, misalnya `cuda`).

## Penutup

Selamat, kamu sudah menjalani seluruh alur kerja PyTorch: menyiapkan dan memuat data, membangun model, melatihnya,
membuat prediksi, lalu menyimpan dan memuat model. Langkah training yang kita habiskan waktu untuk memahaminya
akan dipakai di setiap model sepanjang materi ini, dan juga saat kamu membangun model PyTorch sendiri.

Kode training dan testing yang ditulis berulang ini bisa dibungkus menjadi fungsi supaya lebih ringkas. Itu dibahas nanti.

## Kode lengkap

Berikut seluruh alur kerja dalam satu blok yang bisa dijalankan dari sel kosong: data, model, training,
prediksi, simpan, dan muat. Plot tidak disertakan; kodenya ada di sub-bab Menyatukan (4).

```python
import torch
from torch import nn
from pathlib import Path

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

# Simpan state_dict model
MODEL_PATH = Path("models")
MODEL_PATH.mkdir(parents=True, exist_ok=True)
MODEL_NAME = "01_pytorch_workflow_model_1.pth"
MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME

print(f"Saving model to: {MODEL_SAVE_PATH}")
torch.save(obj=model_1.state_dict(), f=MODEL_SAVE_PATH)

# Muat ke instance baru, lalu pindahkan ke device target
loaded_model_1 = LinearRegressionModelV2()
loaded_model_1.load_state_dict(torch.load(f=MODEL_SAVE_PATH))
loaded_model_1.to(device)

# Bandingkan prediksi model yang dimuat dengan model asli
loaded_model_1.eval()
with torch.inference_mode():
    loaded_model_1_preds = loaded_model_1(X_test)

print(y_preds == loaded_model_1_preds)
```

Baris terakhir mencetak tensor yang semua nilainya `True`.

## Ringkasan

- Simpan `state_dict` dengan `torch.save`, muat dengan `load_state_dict(torch.load(...))`.
- Pindahkan model yang dimuat ke `device` target.
- Bandingkan prediksi untuk memastikan model yang dimuat identik dengan aslinya.
- Seluruh alur kerja: data, model, training, prediksi, simpan, dan muat.
