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

# Pindahkan ke device target
model_1.to(device)
next(model_1.parameters()).device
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

Nama parameternya `linear_layer.weight` dan `linear_layer.bias`. Setelah training, nilainya sangat dekat dengan
0.7 dan 0.3, yaitu nilai yang dipakai untuk membuat data. Di dunia nyata kita tidak akan tahu nilai idealnya.
Contoh ini hanya memperlihatkan bahwa model bergerak menuju parameter yang mewakili datanya.

Loss data latih dan data uji sama-sama turun dari nilai tinggi di awal. Seperti biasa, angka persisnya bisa berbeda
di lingkunganmu. Yang penting arahnya.

Tantangan sebelum lanjut: buat prediksi dengan `model_1` lalu plot di atas data asli.

## Ringkasan

- Pindahkan model dan data ke `device` yang sama dengan `.to(device)`.
- Model `nn.Linear` dilatih dengan loop yang sama: loss `nn.L1Loss`, optimizer `SGD`, 200 epoch.
- Error "tensors on the same device" muncul jika model dan data berada di device berbeda.
- Setelah training, parameter mendekati 0.7 dan 0.3.
