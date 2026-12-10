# Testing Loop

## Learning objectives

- Menulis testing loop dan menggabungkannya dengan training loop.
- Memahami `model.eval()` dan `torch.inference_mode()`.
- Membaca loss data latih dan loss data uji selama training.

Training loop membuat model **belajar** pola dari data latih. Testing loop **mengevaluasi** pola yang sudah dipelajari
pada data yang belum pernah dilihat. Keduanya sama pentingnya. Di sini keduanya ditulis dalam satu loop agar
mudah diikuti. Nanti keduanya bisa dibungkus menjadi fungsi.

## `model.eval()` dan `inference_mode()`

- **`model.train()`**: mode training. Saat melatih, pastikan model ada di mode ini.
- **`model.eval()`**: mematikan pengaturan yang tidak diperlukan saat evaluasi atau testing, seperti lapisan
  *dropout* dan *batch normalization*. Model kita belum memilikinya, tetapi biasakan memanggil `eval()` setiap kali
  menguji. Keduanya ada di `torch.nn`.
- **`torch.inference_mode()`**: mematikan pelacakan gradien dan beberapa hal lain di balik layar. Gradien hanya diperlukan
  saat training, karena saat testing model tidak belajar. `torch.no_grad()` serupa dan sering muncul di kode lama,
  tetapi `inference_mode()` lebih disarankan.

## Langkah testing

1. `model.eval()`.
2. Masuk ke `with torch.inference_mode():`.
3. Forward pass pada **data uji** menghasilkan `test_pred`.
4. Hitung `test_loss` dengan loss function yang sama, antara `test_pred` dan `y_test`.
5. Cetak hasilnya.

Ingat aturan emas: training loop memakai data latih, testing loop memakai data uji. Jangan biarkan model melihat
data uji sebelum evaluasi. Itu ibarat mahasiswa yang diberi soal ujian sebelum ujiannya, sehingga hasilnya menyesatkan.

## Kode lengkap

```python
torch.manual_seed(42)
model_0 = LinearRegressionModel()  # parameter acak lagi
loss_fn = nn.L1Loss()
optimizer = torch.optim.SGD(params=model_0.parameters(), lr=0.01)

epochs = 100

for epoch in range(epochs):
    ### Training
    model_0.train()
    y_pred = model_0(X_train)
    loss = loss_fn(y_pred, y_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    ### Testing
    model_0.eval()
    with torch.inference_mode():
        test_pred = model_0(X_test)
        test_loss = loss_fn(test_pred, y_test)

    # Cetak setiap 10 epoch
    if epoch % 10 == 0:
        print(f"Epoch: {epoch} | Loss: {loss} | Test loss: {test_loss}")
```

Output-nya berupa satu baris setiap 10 epoch. Nilai loss bergantung pada lingkungan, tetapi arahnya jelas:
**loss data latih dan data uji sama-sama turun**, dan `weights` serta `bias` bergerak ke arah 0.7 dan 0.3.

Catatan:

- `epoch % 10 == 0` membuat kita mencetak setiap 10 epoch agar tidak memenuhi layar. Isi cetakannya bisa kamu
  sesuaikan, misalnya menambah metrik lain seperti akurasi di bab berikutnya.
- Loss pada data uji disebut *test loss* karena dihitung pada data uji.

## Memeriksa hasilnya

Cek parameter setelah training:

```python
model_0.state_dict()
```

Nilainya sudah dekat dengan 0.7 (`weights`) dan 0.3 (`bias`). Lalu buat prediksi dan plot:

```python
with torch.inference_mode():
    y_preds_new = model_0(X_test)

plot_predictions(predictions=y_preds_new)
```

Titik merah sekarang hampir menimpa titik hijau. Loss data uji biasanya belum serendah loss data latih, jadi masih ada
ruang untuk diperbaiki. Misalnya dengan melatih lebih lama.

## Ringkasan

- Training loop belajar dari data latih. Testing loop mengevaluasi pada data uji.
- Gunakan `model.eval()` dan `torch.inference_mode()` saat menguji.
- Cetak loss secara berkala untuk memantau training.
- Loss data latih dan data uji yang sama-sama turun menandakan model belajar dengan benar.
