# DataLoader dari Dataset Buatan

## Learning objectives

- Mengubah dataset buatan sendiri menjadi `DataLoader`.
- Memeriksa bentuk satu batch.
- Menyadari bahwa kelas dataset buatan bisa disimpan dan dipakai ulang.

Dataset yang kita tulis sendiri tetap bisa dipakai dengan `DataLoader` bawaan PyTorch. Kita kerjakan langkah yang sama seperti sebelumnya, kali ini dengan
`train_data_custom` dan `test_data_custom`.

## Kodenya

```python
from torch.utils.data import DataLoader

BATCH_SIZE = 32
NUM_WORKERS = 0   # bawaan DataLoader; bisa juga os.cpu_count()

train_dataloader_custom = DataLoader(dataset=train_data_custom,  # dataset buatan sendiri
                                     batch_size=BATCH_SIZE,
                                     num_workers=NUM_WORKERS,
                                     shuffle=True)               # acak data latih

test_dataloader_custom = DataLoader(dataset=test_data_custom,
                                    batch_size=BATCH_SIZE,
                                    num_workers=NUM_WORKERS,
                                    shuffle=False)               # jangan acak data uji

train_dataloader_custom, test_dataloader_custom
```

- `num_workers` menentukan jumlah core CPU untuk memuat data. Nilai bawaan `DataLoader` adalah **0**. Biasanya makin tinggi makin baik, tetapi kamu bisa mencoba nilai yang paling
  cocok dengan model dan perangkat kerasmu. Bisa juga `os.cpu_count()` atau angka tetap.
- `batch_size`, `num_workers`, dan `shuffle` bekerja sama seperti sebelumnya. Hasilnya dua instance `torch.utils.data.DataLoader`.

## Memeriksa satu batch

```python
img_custom, label_custom = next(iter(train_dataloader_custom))
img_custom.shape, label_custom.shape
```

```text title="Output"
(torch.Size([32, 3, 64, 64]), torch.Size([32]))
```

Batch berisi 32 gambar dengan tiga kanal warna berukuran 64 × 64 (sesuai transformasi yang kita atur), dan 32 label. Ukuran gambar bisa kamu ubah sesuai model dan
seberapa banyak informasi yang ingin dimuat dalam gambar (umumnya gambar yang lebih besar menyimpan lebih banyak informasi).

Jika `BATCH_SIZE` diganti 64, bentuk batch berubah menjadi `[64, 3, 64, 64]`. Ukuran batch yang baik adalah kelipatan 8 karena membantu komputasi. Jika diganti 1, bentuknya
`[1, 3, 64, 64]`.

## Pelajaran

Kode `ImageFolderCustom` memang cukup panjang, tetapi cukup ditulis **sekali**. Jika datasetmu selalu berformat seperti ini, kelas itu bisa dipakai ulang. Kamu bisa
menyimpannya di file bantu (misalnya `data_setup.py`) lalu mengimpornya, daripada menulis ulang. Itulah yang dilakukan PyTorch dengan `torchvision.datasets.ImageFolder`.

Secara umum, kamu akan bisa memuat data dengan fungsi dataset yang sudah ada dari pustaka domain (`torchaudio`, `torchtext`, `torchvision`, `torchrec`, dan nanti `torchdata`
saat sudah keluar dari beta). Jika kamu butuh versi sendiri, wariskan `torch.utils.data.Dataset` dan tambahkan fungsimu.

Berikutnya: **data augmentation**, yaitu memanipulasi gambar agar keragaman data latih meningkat secara buatan. Kita sempat menyinggungnya pada transformasi.

## Ringkasan

- Dataset buatan sendiri bisa langsung dipakai dengan `DataLoader`.
- `num_workers` bawaan `DataLoader` adalah 0. Atur sesuai perangkat kerasmu.
- Satu batch: `[32, 3, 64, 64]` untuk gambar dan `[32]` untuk label.
- Simpan kelas dataset di file bantu agar bisa dipakai ulang.
