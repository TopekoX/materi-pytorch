# Fungsi Train Step

## Learning objectives

- Membungkus training loop menjadi fungsi `train_step`.
- Menentukan parameter fungsi (model, data loader, loss, optimizer, akurasi, device).
- Memahami mengapa fungsi mengurangi risiko kesalahan.

Kita sudah menulis kode training dan evaluasi berkali-kali. Kini kita bungkus menjadi fungsi. Selain praktik yang baik, ini
mengurangi kesalahan: jika kita sudah punya loop yang berfungsi untuk masalah kita, simpan sebagai fungsi dan panggil
berulang-ulang.

Kita membuat dua fungsi: **`train_step`** untuk satu langkah training dan **`test_step`** untuk satu langkah testing.
(Nama ini hanya pilihan; panggil sesukamu.) Lalu untuk setiap epoch kita tinggal memanggil keduanya.

## Parameternya

Apa saja yang dibutuhkan `train_step`?

| Parameter | Keterangan |
| --- | --- |
| `model` | `torch.nn.Module` yang akan dilatih |
| `data_loader` | `torch.utils.data.DataLoader` |
| `loss_fn` | Loss function |
| `optimizer` | `torch.optim.Optimizer` |
| `accuracy_fn` | Fungsi akurasi (nilai tambah) |
| `device` | Perangkat target, bawaannya `device` yang sudah diatur, agar kode device agnostic |

*Type hint* di atas bukan keharusan, tetapi relatif baru di Python dan makin sering muncul. Ia membantu orang memahami apa yang
diharapkan kode kita. Empat parameter pertama paling penting.

## Kodenya

```python
def train_step(model: torch.nn.Module,
               data_loader: torch.utils.data.DataLoader,
               loss_fn: torch.nn.Module,
               optimizer: torch.optim.Optimizer,
               accuracy_fn,
               device: torch.device = device):
    """Melakukan satu langkah training: model belajar dari data_loader."""
    train_loss, train_acc = 0, 0

    # Mode training (bawaan, tetapi dipanggil agar pasti)
    model.train()

    # Loop melalui batch
    for batch, (X, y) in enumerate(data_loader):
        # Pindahkan data ke device target
        X, y = X.to(device), y.to(device)

        # 1. Forward pass (keluaran berupa logit)
        y_pred = model(X)

        # 2. Hitung loss dan akurasi per batch
        loss = loss_fn(y_pred, y)
        train_loss += loss
        train_acc += accuracy_fn(y_true=y,
                                 y_pred=y_pred.argmax(dim=1))  # logit -> label

        # 3. Zero grad
        optimizer.zero_grad()

        # 4. Backpropagation
        loss.backward()

        # 5. Optimizer step
        optimizer.step()

    # Rata-ratakan loss dan akurasi per batch (di luar loop batch)
    train_loss /= len(data_loader)
    train_acc /= len(data_loader)
    print(f"Train loss: {train_loss:.5f} | Train acc: {train_acc:.2f}%")
```

Yang berubah dari loop sebelumnya:

- Tidak lagi memakai `model_0` secara tetap, agar fungsi ini bisa dipakai dengan **model apa pun**. `data_loader`, `loss_fn`,
  dan `optimizer` juga datang dari parameter.
- Data dipindahkan ke device target (`X.to(device)`, `y.to(device)`), agar kode device agnostic.
- Kita juga mengakumulasi **akurasi latih** per batch. Keluaran model adalah logit, jadi `argmax(dim=1)` mengubahnya menjadi label
  agar formatnya sama dengan label asli.
- Pencetakan per batch dihapus. Pencetakan dilakukan di **akhir langkah** (di luar loop batch), setelah rata-rata loss dan
  akurasi per batch dihitung.

Jika semuanya benar, `train_step` bisa dipanggil dengan model, data loader, loss, optimizer, fungsi akurasi, dan device, lalu
melakukan seluruh langkah itu otomatis. Kita buktikan nanti.

## Tantangan

Buat fungsi `test_step` dengan format yang sama, berdasarkan testing loop yang sudah ditulis sebelumnya. Kita bahas di
sub-bab berikutnya.

## Ringkasan

- `train_step` membungkus training loop agar bisa dipakai ulang dengan model apa pun.
- Parameter utama: model, data loader, loss function, optimizer; opsional: fungsi akurasi dan device.
- Loss dan akurasi dihitung per batch, lalu dirata-ratakan dan dicetak di akhir langkah.
