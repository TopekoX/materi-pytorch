# Training Loop per Batch

## Learning objectives

- Menulis training loop dan testing loop yang berjalan di atas batch data.
- Menghitung loss per batch lalu merata-ratakannya per epoch.
- Memakai `tqdm` untuk progress bar.

Karena data sudah dipecah menjadi batch oleh `DataLoader`, training loop-nya sedikit berbeda dari yang pernah kita tulis.
Jika notebook terputus (misalnya runtime Colab terputus semalam), jalankan ulang semua sel di atasnya dengan **Run before**
agar data dan `helper_functions.py` diunduh lagi.

!!! important "Optimizer memperbarui sekali per batch"
    Optimizer memperbarui parameter model **sekali per batch**, bukan sekali per epoch. Pemanggilan `optimizer.step()` berada di
    dalam loop batch. Inilah salah satu keuntungan mini-batch: selain lebih hemat memori (tidak memuat 60.000 gambar sekaligus),
    model diperbarui setiap batch, bukan menunggu melihat seluruh dataset.

## Rencana

1. Loop melalui epoch.
2. Loop melalui batch data latih, lakukan langkah training, dan hitung **loss latih per batch**.
3. Loop melalui batch data uji, lakukan langkah testing, dan hitung **loss uji per batch**.
4. Cetak hasilnya.
5. Ukur waktunya.

Model dilatih dan dievaluasi dalam satu loop yang sama.

## `tqdm`

`tqdm` adalah progress bar Python yang sangat baik dan ringan, dan sudah tersedia di Google Colab. Kita memakai `tqdm.auto` yang
otomatis memilih jenis progress bar sesuai lingkungan (notebook Jupyter berbeda dari skrip Python). Cukup bungkus iterator
dengan `tqdm`.

## Kodenya

```python
from tqdm.auto import tqdm

# Atur seed dan mulai timer
torch.manual_seed(42)
train_time_start_on_cpu = timer()

# Jumlah epoch (sengaja kecil agar eksperimen cepat)
epochs = 3

for epoch in tqdm(range(epochs)):
    print(f"Epoch: {epoch}\n-------")

    ### Training
    train_loss = 0

    # Loop melalui batch data latih
    for batch, (X, y) in enumerate(train_dataloader):
        model_0.train()

        # 1. Forward pass
        y_pred = model_0(X)

        # 2. Hitung loss (per batch)
        loss = loss_fn(y_pred, y)
        train_loss += loss  # akumulasikan loss tiap batch

        # 3. Zero grad
        optimizer.zero_grad()

        # 4. Backpropagation
        loss.backward()

        # 5. Optimizer step (sekali per batch)
        optimizer.step()

        # Cetak berapa sampel yang sudah dilihat
        if batch % 400 == 0:
            print(f"Looked at {batch * len(X)}/{len(train_dataloader.dataset)} samples")

    # Rata-ratakan loss latih per batch
    train_loss /= len(train_dataloader)

    ### Testing
    test_loss, test_acc = 0, 0
    model_0.eval()
    with torch.inference_mode():
        for X_test, y_test in test_dataloader:
            # 1. Forward pass
            test_pred = model_0(X_test)

            # 2. Loss (akumulasi)
            test_loss += loss_fn(test_pred, y_test)

            # 3. Akurasi (akumulasi)
            test_acc += accuracy_fn(y_true=y_test, y_pred=test_pred.argmax(dim=1))

        # Rata-ratakan loss dan akurasi uji per batch
        test_loss /= len(test_dataloader)
        test_acc /= len(test_dataloader)

    # Cetak hasil
    print(f"\nTrain loss: {train_loss:.4f} | Test loss: {test_loss:.4f}, Test acc: {test_acc:.4f}")

# Hitung waktu training
train_time_end_on_cpu = timer()
total_train_time_model_0 = print_train_time(start=train_time_start_on_cpu,
                                            end=train_time_end_on_cpu,
                                            device=str(next(model_0.parameters()).device))
```

Penjelasan:

- `enumerate(train_dataloader)` memberi nomor batch (`batch`) beserta `(X, y)`: `X` adalah fitur (gambar) dan `y` label. Konvensinya
  memanggil fitur `X` dan label `y`.
- `model_0.train()` dipanggil untuk memastikan mode training (walau itu bawaannya).
- `train_loss` dimulai dari 0 dan **diakumulasikan** tiap batch. Di akhir loop batch (sudah di dalam loop epoch) kita bagi dengan
  jumlah batch, sehingga menjadi **rata-rata loss per batch** untuk epoch itu. Tanpa pembagian, nilainya akan sangat besar.
- Pencetakan tiap 400 batch (kira-kira lima kali per epoch dari ±1875 batch) menampilkan `0`, `12800`, `25600`, `38400`, dan
  `51200` sampel dari 60.000, karena `batch * len(X)` dengan `len(X) = 32`. Angka 400 bisa diubah sesukamu.
- Pada testing, tidak ada langkah optimizer, hanya forward pass dan perhitungan loss serta akurasi. Digunakan nama `X_test` dan
  `y_test` agar tidak tertukar dengan `X` dan `y` di atas.
- `test_pred.argmax(dim=1)`: keluaran mentah model berupa **logit**. Fungsi akurasi membutuhkan label sebenarnya dan label
  prediksi dalam format yang sama, jadi kita ambil `argmax` untuk mendapatkan indeks logit terbesar sebagai label prediksi.
  Kita bisa melewatkan softmax, karena `argmax` pada logit memberi indeks yang sama.
- Kita **tidak** menghitung akurasi pada data latih, hanya pada data uji.
- `str(next(model_0.parameters()).device)` adalah cara mengecek perangkat tempat parameter model berada (di sini CPU).
- Belum ada fungsi untuk loop ini. Kita menulisnya berulang agar terbiasa, dan akan membungkusnya menjadi fungsi nanti.

Ingat: jika ragu, ketik dan jalankan kodenya. Sub-bab berikutnya menjalankannya.

## Ringkasan

- Loss dihitung dan optimizer diperbarui **per batch**, lalu loss dirata-ratakan per epoch.
- `tqdm` memberi progress bar dengan satu baris kode.
- Pada evaluasi, `argmax(dim=1)` mengubah logit menjadi label sebelum dihitung akurasinya.
