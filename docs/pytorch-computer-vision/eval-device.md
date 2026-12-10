# Evaluasi dengan Device

## Learning objectives

- Mendapatkan dictionary hasil untuk `model_1`.
- Mengenali error ketidakcocokan device antara data dan model.
- Memperbarui `eval_model` agar device agnostic.

Sebelum eksperimen berikutnya, kita buat dictionary hasil untuk `model_1`, seperti `model_0_results`. Nanti semua hasil model bisa
dibandingkan karena semuanya berformat dictionary.

```python
model_1_results = eval_model(model=model_1,
                             data_loader=test_dataloader,
                             loss_fn=loss_fn,
                             accuracy_fn=accuracy_fn)
model_1_results
```

## Error device

Kode ini menghasilkan error:

```text
RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda and cpu!
```

Ini salah satu jebakan di PyTorch, dan di deep learning pada umumnya. Ada pepatah bahwa *model deep learning gagal secara diam-diam*
(*fail silently*). Penyebabnya: data dan model berada di perangkat yang berbeda. `model_1` sudah di GPU, sedangkan `eval_model` yang
kita tulis sebelumnya tidak memindahkan data ke device, sehingga data masih di CPU.

Tiga error terbesar di deep learning:

1. **Ketidakcocokan bentuk** (*shape mismatch*) antara data dan model.
2. **Ketidakcocokan device** antara data dan model (yang baru kita alami).
3. **Ketidakcocokan tipe data** (*dtype*): data bertipe salah untuk dihitung.

## Perbaikan: device agnostic

Sama seperti di `train_step` dan `test_step`, kita pindahkan data ke device target di dalam `eval_model`, dan kita tambahkan parameter
`device` agar bisa diatur ke perangkat mana pun.

```python
def eval_model(model: torch.nn.Module,
               data_loader: torch.utils.data.DataLoader,
               loss_fn: torch.nn.Module,
               accuracy_fn,
               device: torch.device = device):
    """Mengembalikan dictionary berisi hasil model yang memprediksi pada data_loader."""
    loss, acc = 0, 0
    model.eval()
    with torch.inference_mode():
        for X, y in tqdm(data_loader):
            # Jadikan data device agnostic
            X, y = X.to(device), y.to(device)

            # Forward pass
            y_pred = model(X)

            # Akumulasikan loss dan akurasi per batch
            loss += loss_fn(y_pred, y)
            acc += accuracy_fn(y_true=y,
                               y_pred=y_pred.argmax(dim=1))

        # Rata-ratakan
        loss /= len(data_loader)
        acc /= len(data_loader)

    return {"model_name": model.__class__.__name__,
            "model_loss": loss.item(),
            "model_acc": acc}
```

Ingat: jika memungkinkan, selalu tulis kode device agnostic. Jalankan ulang pembuatan dictionary hasil:

```python
model_1_results = eval_model(model=model_1,
                             data_loader=test_dataloader,
                             loss_fn=loss_fn,
                             accuracy_fn=accuracy_fn,
                             device=device)
model_1_results
```

Kini berhasil. Dibandingkan dengan `model_0_results`, baseline masih unggul. Tidak masalah. Sub-bab berikutnya meningkatkan
levelnya ke **convolutional neural network**.

Jika angkamu sedikit berbeda dari contoh, itu wajar karena keacakan. Tetapi jika berbeda jauh, periksa kembali apakah ada sel yang
belum dijalankan dengan benar.

## Ringkasan

- Dictionary hasil memudahkan membandingkan beberapa model.
- Data dan model harus berada di device yang sama, jika tidak muncul `RuntimeError`.
- Tiga error terbesar: ketidakcocokan bentuk, device, dan tipe data.
- Tambahkan parameter `device` dan `.to(device)` agar fungsi evaluasi device agnostic.
