# Model di Garis Lurus

## Learning objectives

- Menyesuaikan `in_features` agar cocok dengan data regresi.
- Melatih model yang sama arsitekturnya dengan `model_1` pada data garis lurus.
- Menyimpulkan bahwa masalahnya ada pada kelinearan model, bukan kapasitas belajar.

Data regresi hanya memiliki satu fitur per sampel, jadi `model_1` perlu disesuaikan sedikit.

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

Kenapa `.cpu()`? Tanpa itu muncul error:

```
TypeError: can't convert cuda:0 device type tensor to numpy.
```

Penyebabnya, `plot_predictions` memakai `matplotlib`, yang bergantung pada NumPy, dan NumPy bekerja di CPU, bukan GPU. Pesan
error-nya menyarankan memanggil `Tensor.cpu()` sebelum memakai tensor dengan NumPy.

Hasilnya: titik merah (prediksi) sangat dekat dengan titik hijau.

## Kesimpulan

- Arsitektur yang sama dengan `model_1` **mampu belajar** pada data garis lurus, dengan sedikit penyesuaian: `in_features`,
  loss function, dan learning rate. Jadi model punya kapasitas untuk belajar.
- Berarti ada sesuatu yang belum kita pakai. Apakah datanya (lingkaran) yang tidak bisa dipelajari, atau modelnya?
- Model kita hanya tersusun dari fungsi **linear**, yaitu garis lurus. Data lingkaran punya sifat **non-linear**.

Petunjuk untuk sub-bab berikutnya: buka dokumentasi `torch.nn` dan lihat bagian *non-linear activations*. Satu fungsi
aktivasi non-linear sebenarnya sudah kita pakai di notebook ini.

## Ringkasan

- Ganti `in_features` menjadi 1 dan gunakan `nn.L1Loss` untuk regresi, lalu model bisa belajar garis lurus.
- Tensor di GPU harus dipanggil `.cpu()` sebelum diplot dengan `matplotlib`.
- Model dengan layer linear mampu belajar data linear, tetapi tidak data melingkar.
