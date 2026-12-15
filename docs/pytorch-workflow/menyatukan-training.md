# Menyatukan (3): Training

## Learning objectives

- Memindahkan model dan data ke device yang sama.
- Melatih `model_1` dengan training dan testing loop device agnostic.
- Memahami error "tensor harus di device yang sama".

## Pindahkan model ke device

Secara bawaan model berada di CPU. Cek dan pindahkan ke device target:

```python
# Device model saat ini
next(model_1.parameters()).device
```

```text title="Output"
device(type='cpu')
```

```python
# Pindahkan ke device target
model_1.to(device)
next(model_1.parameters()).device
```

Jika GPU tersedia:

```text title="Output"
device(type='cuda', index=0)
```

Setelah `.to(device)`, parameter model ada di device target. Jika `device` adalah `cuda`, parameter pindah ke
memori GPU. Jika tidak ada GPU, `device` adalah `cpu` dan hasilnya tetap sama seperti sebelumnya.

## Loss function dan optimizer

Langkah yang sama: kita butuh loss function, optimizer, serta training dan testing loop.

```python
# Loss function
loss_fn = nn.L1Loss()  # sama dengan MAE

# Optimizer
optimizer = torch.optim.SGD(params=model_1.parameters(),  # parameter yang dioptimalkan
                            lr=0.01)
```

`SGD` adalah *stochastic gradient descent*, sedangkan Adam adalah pilihan populer lain. Untuk learning rate,
`0.0001` adalah langkah kecil dan `0.1` langkah besar. Langkah yang terlalu besar membuat model "meledak", dan langkah
yang terlalu kecil membuat model tidak belajar. `params` harus diisi lebih dulu, yaitu parameter yang ingin dioptimalkan,
di sini `model_1.parameters()`.

## Training loop

```python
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

    # 1. Forward pass
    y_pred = model_1(X_train)

    # 2. Hitung loss
    loss = loss_fn(y_pred, y_train)

    # 3. Nolkan gradien optimizer
    optimizer.zero_grad()

    # 4. Backpropagation
    loss.backward()

    # 5. Langkah optimizer
    optimizer.step()

    ### Testing
    model_1.eval()
    with torch.inference_mode():
        test_pred = model_1(X_test)
        test_loss = loss_fn(test_pred, y_test)

    # Cetak setiap 10 epoch
    if epoch % 10 == 0:
        print(f"Epoch: {epoch} | Loss: {loss} | Test loss: {test_loss}")
```

```text title="Output"
Epoch: 0 | Loss: 0.5552 | Test loss: 0.5740
Epoch: 10 | Loss: 0.4400 | Test loss: 0.4393
Epoch: 20 | Loss: 0.3248 | Test loss: 0.3046
Epoch: 30 | Loss: 0.2095 | Test loss: 0.1698
Epoch: 40 | Loss: 0.0943 | Test loss: 0.0351
Epoch: 50 | Loss: 0.0239 | Test loss: 0.0478
Epoch: 60 | Loss: 0.0200 | Test loss: 0.0458
Epoch: 70 | Loss: 0.0165 | Test loss: 0.0375
Epoch: 80 | Loss: 0.0131 | Test loss: 0.0299
Epoch: 90 | Loss: 0.0097 | Test loss: 0.0217
Epoch: 100 | Loss: 0.0062 | Test loss: 0.0141
Epoch: 110 | Loss: 0.0028 | Test loss: 0.0058
Epoch: 120 | Loss: 0.0013 | Test loss: 0.0138
Epoch: 130 | Loss: 0.0013 | Test loss: 0.0138
Epoch: 140 | Loss: 0.0013 | Test loss: 0.0138
Epoch: 150 | Loss: 0.0013 | Test loss: 0.0138
Epoch: 160 | Loss: 0.0013 | Test loss: 0.0138
Epoch: 170 | Loss: 0.0013 | Test loss: 0.0138
Epoch: 180 | Loss: 0.0013 | Test loss: 0.0138
Epoch: 190 | Loss: 0.0013 | Test loss: 0.0138
```

Angkanya dibulatkan. Di GPU bisa ada selisih kecil.

Ini langkah yang sama dengan sebelumnya, ditambah satu hal baru: **data dipindahkan ke device target**.

### Error "device berbeda"

Jika data tidak dipindahkan, kamu akan melihat error seperti:

```
RuntimeError: Expected all tensors to be on the same device ...
```

Penyebabnya: model sudah di GPU, tetapi data masih di CPU. Selain error bentuk (*shape*), ini salah satu masalah
paling sering di PyTorch: **semua yang dihitung bersama harus ada di device yang sama.** Karena model sudah memakai
kode device agnostic, datanya pun harus begitu.

Dengan kode device agnostic, program berjalan di GPU jika ada. Jika tidak, otomatis di CPU.

## Memeriksa parameter

```python
model_1.state_dict()
```

Jika model ada di GPU:

```text title="Output"
OrderedDict([('linear_layer.weight', tensor([[0.6968]], device='cuda:0')),
             ('linear_layer.bias', tensor([0.3025], device='cuda:0'))])
```

Nama parameternya `linear_layer.weight` dan `linear_layer.bias`. Setelah training, nilainya sangat dekat dengan
0.7 dan 0.3, yaitu nilai yang dipakai untuk membuat data. Di dunia nyata kita tidak akan tahu nilai idealnya.
Contoh ini hanya memperlihatkan bahwa model bergerak menuju parameter yang mewakili datanya.

Loss data latih dan data uji sama-sama turun dari nilai tinggi di awal. Seperti biasa, angka persisnya bisa berbeda
di lingkunganmu. Yang penting arahnya.

Tantangan sebelum lanjut: buat prediksi dengan `model_1` lalu plot di atas data asli.

## Kode lengkap

Berikut kode dari awal sampai training selesai, dalam satu blok yang bisa dijalankan dari sel kosong.
Isinya gabungan kode device agnostic, data, model, dan training loop.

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

print(model_1.state_dict())
```

Kode ini mencetak device yang dipakai, loss setiap 10 epoch, lalu parameter yang mendekati 0.7 dan 0.3.
Di sini angka loss tidak dibulatkan.

## Ringkasan

- Pindahkan model dan data ke `device` yang sama dengan `.to(device)`.
- Model `nn.Linear` dilatih dengan loop yang sama: loss `nn.L1Loss`, optimizer `SGD`, 200 epoch.
- Error "tensors on the same device" muncul jika model dan data berada di device berbeda.
- Setelah training, parameter mendekati 0.7 dan 0.3.
