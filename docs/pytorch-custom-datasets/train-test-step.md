# Fungsi Train Step dan Test Step

## Learning objectives

- Menulis `train_step` dan `test_step` yang generik.
- Menghitung akurasi langsung di dalam fungsi tanpa fungsi akurasi terpisah.
- Memahami mengapa fungsi seperti ini bisa dipakai di banyak model dan data.

Kita tulis ulang fungsi training dan testing untuk dataset kustom. Hampir tidak ada yang berubah, karena kita menulisnya secara **generik**: bisa dipakai dengan hampir semua
model dan data loader.

- `train_step`: menerima model dan data loader, lalu melatih model pada data loader itu.
- `test_step`: menerima model dan data loader, lalu mengevaluasinya.

Masing-masing menerima data loader-nya sendiri: data latih untuk `train_step`, data uji untuk `test_step`.

## `train_step`

```python
def train_step(model: torch.nn.Module,
               dataloader: torch.utils.data.DataLoader,
               loss_fn: torch.nn.Module,
               optimizer: torch.optim.Optimizer,
               device=device):
    # Mode training
    model.train()

    # Siapkan nilai loss dan akurasi latih (diakumulasi per batch)
    train_loss, train_acc = 0, 0

    # Loop melalui batch pada data loader
    for batch, (X, y) in enumerate(dataloader):
        # Kirim data ke device target
        X, y = X.to(device), y.to(device)

        # 1. Forward pass
        y_pred = model(X)

        # 2. Hitung dan akumulasikan loss
        loss = loss_fn(y_pred, y)
        train_loss += loss.item()

        # 3. Zero grad optimizer
        optimizer.zero_grad()

        # 4. Backpropagation
        loss.backward()

        # 5. Optimizer step
        optimizer.step()

        # Hitung dan akumulasikan akurasi per batch
        y_pred_class = torch.argmax(torch.softmax(y_pred, dim=1), dim=1)
        train_acc += (y_pred_class == y).sum().item() / len(y_pred)

    # Rata-ratakan loss dan akurasi per batch (di luar loop batch)
    train_loss = train_loss / len(dataloader)
    train_acc = train_acc / len(dataloader)
    return train_loss, train_acc
```

- Fungsi ini menerima model, data loader, loss function, dan optimizer. Perangkat target (`device`) bawaannya `device` yang sudah diatur.
- Kita memanggil `model.train()` lebih dulu, lalu menyiapkan `train_loss` dan `train_acc` yang diakumulasikan per batch, karena kita bekerja dengan batch.
- Lima langkah optimisasi (lagu tidak resmi PyTorch): forward pass, hitung loss, zero grad, backpropagation, optimizer step.
- `loss.item()` mengambil satu angka dari tensor loss.
- **Akurasi** dihitung langsung di sini (tidak ada fungsi akurasi terpisah), karena metriknya sederhana. Keluaran model adalah logit mentah, sehingga untuk mendapat kelas kita
  `softmax` lalu `argmax` pada dimensi 1 (label prediksi). Kita bandingkan dengan label asli, jumlahkan yang benar (`sum().item()`), lalu bagi dengan jumlah sampel (`len(y_pred)`):
  itulah rumus akurasi.
- Di luar loop batch, loss dan akurasi dirata-ratakan per batch (dibagi `len(dataloader)`), sehingga memberi rata-rata per epoch.

## `test_step`

Kita tidak butuh optimizer, karena kita tidak mengoptimalkan apa pun, hanya mengevaluasi.

```python
def test_step(model: torch.nn.Module,
              dataloader: torch.utils.data.DataLoader,
              loss_fn: torch.nn.Module,
              device=device):
    # Mode evaluasi
    model.eval()

    # Siapkan nilai loss dan akurasi uji
    test_loss, test_acc = 0, 0

    # Inference mode: matikan pelacakan gradien dan hal lain yang tidak perlu saat testing
    with torch.inference_mode():
        # Loop melalui batch
        for batch, (X, y) in enumerate(dataloader):
            # Kirim data ke device target
            X, y = X.to(device), y.to(device)

            # 1. Forward pass (logit mentah)
            test_pred_logits = model(X)

            # 2. Hitung dan akumulasikan loss
            loss = loss_fn(test_pred_logits, y)
            test_loss += loss.item()

            # 3. Hitung dan akumulasikan akurasi
            test_pred_labels = test_pred_logits.argmax(dim=1)
            test_acc += (test_pred_labels == y).sum().item() / len(test_pred_labels)

    # Rata-ratakan loss dan akurasi per batch
    test_loss = test_loss / len(dataloader)
    test_acc = test_acc / len(dataloader)
    return test_loss, test_acc
```

- `model.eval()` dan `torch.inference_mode()` dipakai karena kita hanya mengevaluasi: PyTorch tidak perlu melacak gradien dan hal lain yang berguna saat training tetapi tidak saat testing.
- Variabel `batch` tidak dipakai, tetapi tetap ditulis kalau suatu saat dibutuhkan.
- Pada `test_step`, kita bisa langsung `argmax` pada logit tanpa `softmax`. Hasilnya sama. Di `train_step`, `softmax` dipakai hanya untuk kelengkapan (jika kamu menginginkan probabilitas
  prediksi). Cobalah dengan dan tanpa `softmax`, hasilnya sama.
- Fungsi mengembalikan `test_loss` dan `test_acc`.

Dua fungsi ini kita tulis dalam kira-kira sepuluh menit, padahal di bab sebelumnya butuh waktu jauh lebih lama. Itu tanda kemajuanmu.

Tujuannya agar kita bisa memanggilnya di dalam loop epoch, sehingga cukup menulis sekali dan memanggilnya untuk model apa pun.

## Tantangan

Buat fungsi `train` yang menggabungkan keduanya dan mengulang sebanyak sejumlah epoch. Ia perlu menerima jumlah epoch, data loader latih dan uji, model, loss function,
optimizer, dan (mungkin) device. Kita kerjakan di sub-bab berikutnya.

## Ringkasan

- `train_step` melatih satu epoch penuh (loss dan akurasi dihitung per batch, dirata-ratakan di akhir).
- `test_step` mengevaluasi tanpa optimizer, di dalam `model.eval()` dan `torch.inference_mode()`.
- Akurasi dihitung langsung: `(label prediksi == label asli).sum().item() / jumlah sampel`.
- Fungsi generik bisa dipakai ulang untuk banyak model.
