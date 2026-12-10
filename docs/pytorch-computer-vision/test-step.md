# Fungsi Test Step

## Learning objectives

- Membungkus testing loop menjadi fungsi `test_step`.
- Memahami mengapa `test_step` tidak butuh optimizer.
- Memahami bahwa penyesuaian metrik harus tetap di dalam context manager `inference_mode`.

Setelah `train_step`, kita lakukan hal yang sama untuk loop testing.

## Parameternya

Sama seperti `train_step`, tetapi **tanpa optimizer**, karena saat testing kita tidak mengoptimalkan apa pun, hanya mengevaluasi.

| Parameter | Keterangan |
| --- | --- |
| `model` | `torch.nn.Module` yang dievaluasi |
| `data_loader` | `DataLoader` data uji |
| `loss_fn` | Loss function |
| `accuracy_fn` | Fungsi akurasi |
| `device` | Perangkat target (bawaan: `device` yang sudah diatur) |

## Kodenya

```python
def test_step(model: torch.nn.Module,
              data_loader: torch.utils.data.DataLoader,
              loss_fn: torch.nn.Module,
              accuracy_fn,
              device: torch.device = device):
    """Melakukan satu langkah testing: model mengevaluasi data_loader."""
    test_loss, test_acc = 0, 0

    # Mode evaluasi
    model.eval()

    # Inference mode: matikan pelacakan gradien
    with torch.inference_mode():
        for X, y in data_loader:
            # Pindahkan data ke device target
            X, y = X.to(device), y.to(device)

            # 1. Forward pass (keluaran berupa logit)
            test_pred = model(X)

            # 2. Akumulasikan loss dan akurasi per batch
            test_loss += loss_fn(test_pred, y)
            test_acc += accuracy_fn(y_true=y,
                                    y_pred=test_pred.argmax(dim=1))  # logit -> label

        # Rata-ratakan loss dan akurasi per batch
        test_loss /= len(data_loader)
        test_acc /= len(data_loader)

        # Cetak hasil
        print(f"Test loss: {test_loss:.5f} | Test acc: {test_acc:.2f}%\n")
```

Beberapa hal penting:

- Saat membuat prediksi (**inference**), letakkan model dalam `eval()` dan lakukan prediksi di dalam `inference_mode()` untuk
  mendapat percepatan sebanyak mungkin.
- Di dalam fungsi, kita cukup menulis `for X, y in data_loader`, tanpa harus menamainya `X_test` dan `y_test`.
- Data dipindahkan ke device target agar kode device agnostic, sama seperti model.
- Keluaran model adalah **logit**, jadi `argmax(dim=1)` mengubahnya menjadi label prediksi.
- Perhatikan penyesuaian rata-rata dan pencetakan hasil: itu berada **di luar loop batch tetapi masih di dalam context manager**.
  Ini penting. Jika kamu mengubah nilai yang dibuat di dalam context manager, lakukan di konteks itu juga, jika tidak PyTorch
  bisa memunculkan error. Silakan coba tulis di luarnya dan lihat hasilnya.
- Bila ingin akurasi dalam format persen yang lebih utuh, kamu bisa mengalikannya dengan 100. Jumlah desimal bebas.

## Menyatukan keduanya

Dengan dua fungsi ini, loop optimisasi kita menjadi sangat ringkas: untuk setiap epoch, panggil `train_step`, lalu `test_step`,
dengan parameter yang sesuai. Fungsi-fungsi seperti ini bisa disimpan di file seperti `helper_functions.py` lalu diimpor, sehingga
kita tidak menulis ulang training loop. Contohnya akan kita lihat nanti. Sub-bab berikutnya memakainya untuk melatih `model_1`.

## Ringkasan

- `test_step` mirip `train_step`, tetapi tanpa optimizer dan tanpa langkah backpropagation.
- Gunakan `model.eval()` dan `torch.inference_mode()` untuk prediksi.
- Penyesuaian metrik harus tetap di dalam context manager `inference_mode`.
