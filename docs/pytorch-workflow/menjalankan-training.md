# Menjalankan Training

## Learning objectives

- Menjalankan training loop epoch demi epoch dan mengamati loss serta parameter.
- Menilai kemajuan model dari arah perubahan loss.
- Memeriksa prediksi setelah training.

Sekarang kita lihat training loop bekerja. Mulai dari model baru supaya parameternya acak lagi.

## Mulai dari model baru

```python
torch.manual_seed(42)
model_0 = LinearRegressionModel()
model_0.state_dict()
```

Parameternya acak (`weights` dan `bias`). Kita juga membuat ulang `loss_fn` dan `optimizer` untuk `model_0` yang baru
ini, dengan `nn.L1Loss()` dan `torch.optim.SGD(params=model_0.parameters(), lr=0.01)`. Learning rate 0.01 termasuk
langkah yang relatif besar. Makin besar learning rate, makin banyak parameter berubah di setiap langkah.

## Satu epoch, berulang kali

Jalankan satu epoch (sel training loop dari sub-bab sebelumnya), dan tambahkan cetak loss dan `state_dict()`:

```python
epochs = 1

for epoch in range(epochs):
    model_0.train()
    y_pred = model_0(X_train)
    loss = loss_fn(y_pred, y_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"Loss: {loss}")
    print(model_0.state_dict())
```

Jalankan sel ini berulang kali, dan perhatikan:

- **Loss turun** setiap kali.
- `weights` dan `bias` bergeser ke arah nilai ideal (0.7 dan 0.3), sedikit demi sedikit.

Setelah sekitar sepuluh kali, loss sudah di sekitar 0.1 dan `bias` mendekati nilai sebenarnya. Itulah gradient descent
yang bekerja: PyTorch menghitung gradien, dan optimizer melangkah menuju minimum.

!!! note "Angkanya bisa berbeda"
    Nilai persis di layarmu mungkin berbeda dengan yang di contoh karena unsur acak di machine learning.
    Yang lebih penting adalah **arahnya**: jika loss di tempatmu juga turun dan parameter mendekati 0.7 dan 0.3,
    artinya benar. Karena itu loss yang makin rendah adalah cara praktis mengukur kemajuan model.

Di dunia nyata kita tidak tahu nilai parameter yang ideal. Di sinilah evaluasi model berperan, dan dibahas di
sub-bab berikutnya.

## Periksa prediksi

Bandingkan prediksi sekarang dengan prediksi awal yang acak:

```python
with torch.inference_mode():
    y_preds_new = model_0(X_test)

plot_predictions(predictions=y_preds_new)
```

Titik merah bergerak mendekati titik hijau. Dengan hanya sekitar sepuluh langkah training, prediksinya sudah jauh
lebih baik. Selisih antara prediksi model dan hasil ideal berkurang berkat backpropagation dan gradient descent.

## Tantangan

Ubah `epochs` menjadi 100, jalankan lagi, lalu lihat seberapa rendah loss bisa turun. Buat prediksi dan plot hasilnya.
Setelah itu, kita tulis testing loop untuk mengevaluasi model secara sistematis.

## Ringkasan

- Setiap epoch menurunkan loss dan menggeser parameter ke arah nilai ideal.
- Ukuran kemajuan praktis adalah loss yang makin rendah (lower is better).
- Angka persisnya bisa berbeda antar lingkungan, yang penting arahnya sama.
- Prediksi model membaik: titik merah mendekati titik hijau.
