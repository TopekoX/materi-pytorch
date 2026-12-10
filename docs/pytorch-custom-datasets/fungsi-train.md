# Fungsi Train

## Learning objectives

- Menggabungkan `train_step` dan `test_step` dalam satu fungsi `train`.
- Mencatat hasil tiap epoch dalam dictionary.
- Menampilkan progress bar dengan `tqdm`.

Tujuan kita: tidak menulis ulang kode terus-menerus. Dengan menyusunnya sebagai fungsi, kita bisa mengimpornya nanti untuk melatih model lain.

## Rencana

Fungsi `train` menerima parameter model, data loader latih dan uji, optimizer, dan loss function, lalu memanggil `train_step` dan `test_step` di dalam loop epoch.
Masukannya mirip `train_step` dan `test_step`. Kita juga ingin progress bar, jadi memakai `tqdm.auto`.

## Kodenya

```python
from tqdm.auto import tqdm

# 1. Buat fungsi train yang menerima parameter model
def train(model: torch.nn.Module,
          train_dataloader: torch.utils.data.DataLoader,
          test_dataloader: torch.utils.data.DataLoader,
          optimizer: torch.optim.Optimizer,
          loss_fn: torch.nn.Module = nn.CrossEntropyLoss(),
          epochs: int = 5,
          device=device):

    # 2. Buat dictionary hasil kosong
    results = {"train_loss": [],
               "train_acc": [],
               "test_loss": [],
               "test_acc": []}

    # 3. Loop melalui epoch
    for epoch in tqdm(range(epochs)):
        train_loss, train_acc = train_step(model=model,
                                           dataloader=train_dataloader,
                                           loss_fn=loss_fn,
                                           optimizer=optimizer,
                                           device=device)
        test_loss, test_acc = test_step(model=model,
                                        dataloader=test_dataloader,
                                        loss_fn=loss_fn,
                                        device=device)

        # 4. Cetak apa yang terjadi
        print(f"Epoch: {epoch+1} | "
              f"train_loss: {train_loss:.4f} | "
              f"train_acc: {train_acc:.4f} | "
              f"test_loss: {test_loss:.4f} | "
              f"test_acc: {test_acc:.4f}")

        # 5. Perbarui dictionary hasil
        results["train_loss"].append(train_loss)
        results["train_acc"].append(train_acc)
        results["test_loss"].append(test_loss)
        results["test_acc"].append(test_acc)

    # 6. Kembalikan hasil di akhir (di luar loop epoch)
    return results
```

Penjelasan:

- Loss function bawaan `nn.CrossEntropyLoss()` karena kita mengerjakan klasifikasi multiclass. Jumlah epoch bawaan 5, dan `device` bawaan adalah device yang sudah diatur.
- **Dictionary hasil** dibuat di awal untuk melacak hasil tiap epoch: berapa loss pada epoch ke-0, berapa akurasi pada epoch ke-3, dan seterusnya. Setiap kunci berisi list kosong
  yang kita `append` setiap epoch. Pola ini mirip dictionary hasil model sebelumnya (`model_0_results`), tetapi diisi seiring training. Ini hanya satu cara yang bisa dipakai; nanti kamu
  mungkin butuh fungsionalitas yang berbeda, dan bebas mengubahnya.
- Di dalam loop epoch, `train_step` dipanggil dengan data loader latih dan optimizer, lalu `test_step` dengan data loader uji tanpa optimizer. Keduanya mengembalikan loss dan akurasi.
- Pencetakan dilakukan **di dalam loop** agar kita melihat kemajuan model selama training. Empat desimal cukup untuk tampilan yang rapi.
- Dictionary hasil dikembalikan **di luar loop epoch**.
- Tidak ada yang lebih menyenangkan daripada menonton jaringan saraf berlatih, jadi progress bar `tqdm` sangat membantu.

Jika ada garis merah atau galat sintaks, periksa dulu apakah ada koma yang terlewat di daftar parameter.

Fungsi ini besar, tetapi itulah alasan menulis kodenya sekarang: kita bisa memakainya berkali-kali nanti. Berikutnya kita memakainya untuk melatih dan mengevaluasi `model_0`.

## Ringkasan

- `train` menggabungkan `train_step` dan `test_step` dalam loop epoch dan mencetak hasil tiap epoch.
- Dictionary hasil melacak loss dan akurasi latih dan uji di tiap epoch.
- Fungsi ini bisa dipakai ulang untuk melatih model lain tanpa menulis ulang kode.
