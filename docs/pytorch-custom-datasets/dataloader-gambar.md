# DataLoader untuk Gambar

## Learning objectives

- Mengubah `train_data` dan `test_data` menjadi `DataLoader`.
- Memahami parameter `batch_size`, `num_workers`, dan `shuffle`.
- Memeriksa bentuk batch dari DataLoader.

Kita masih mengikuti alur kerja PyTorch: dataset kustom sudah menjadi tensor (`Dataset`), sekarang kita jadikan `DataLoader` agar bisa diiterasi dan dibagi
menjadi batch. Cara ini berlaku untuk semua jenis data di PyTorch: gambar, teks, audio, dan lainnya.

## Mengapa batch?

`DataLoader` mengubah dataset menjadi *iterable* dan kita bisa mengatur **batch size** agar model melihat `batch_size` gambar sekaligus. Alasannya: seandainya ada
100.000 gambar (seperti Food 101), memuat semuanya sekaligus bisa menghabiskan memori perangkat keras. GPU yang dipakai di sini hanya punya sekitar 15 hingga 16 GB.
Memuat ratusan ribu gambar sambil menghitung dengan model PyTorch bisa menyebabkan kehabisan memori. Dengan DataLoader, model melihat misalnya 32 gambar sekaligus
dan memanfaatkan memori yang ada.

## Kodenya

```python
import os
from torch.utils.data import DataLoader

BATCH_SIZE = 1
NUM_WORKERS = 1   # bisa juga os.cpu_count() untuk memakai semua core CPU

train_dataloader = DataLoader(dataset=train_data,
                              batch_size=BATCH_SIZE,
                              num_workers=NUM_WORKERS,
                              shuffle=True)

test_dataloader = DataLoader(dataset=test_data,
                             batch_size=BATCH_SIZE,
                             num_workers=NUM_WORKERS,
                             shuffle=False)

train_dataloader, test_dataloader
```

- **`batch_size`**: jumlah sampel per batch. Kita mulai dari 1 untuk melihat perilakunya.
- **`num_workers`**: jumlah core CPU yang dipakai untuk memuat data. Umumnya makin tinggi makin baik. `os.cpu_count()` memberi jumlah CPU di perangkatmu
  (di Colab biasanya 2). Jika diatur 1, hanya satu core yang dipakai. Jika `os.cpu_count()`, semua core yang tersedia dipakai.
- **`shuffle=True`** pada data latih agar model tidak mengenali urutan tertentu. **`shuffle=False`** pada data uji agar urutannya selalu sama saat evaluasi.

Ini hyperparameter yang bisa kamu atur sesuka hati. Hasilnya dua objek `torch.utils.data.DataLoader`.

## Panjang DataLoader

Dengan `batch_size=1`, panjang DataLoader sama dengan panjang dataset: **225** dan **75**. Jika `batch_size=32`, panjangnya menjadi:

- Data latih: 225 ÷ 32 ≈ 7,03, dibulatkan ke atas menjadi **8 batch**.
- Data uji: 75 ÷ 32 ≈ 2,34, dibulatkan ke atas menjadi **3 batch**.

Pembulatan terjadi bila ada sisa data. (Pastikan `batch_size` benar-benar diteruskan ke kedua DataLoader.)

## Bentuk batch

```python
img, label = next(iter(train_dataloader))

# Ukuran batch sekarang 1; boleh diubah
print(f"Image shape: {img.shape} -> [batch_size, color_channels, height, width]")
print(f"Label shape: {label.shape}")
```

```text title="Output"
Image shape: torch.Size([1, 3, 64, 64]) -> [batch_size, color_channels, height, width]
Label shape: torch.Size([1])
```

DataLoader menambahkan **dimensi batch** di depan gambar dan label. Jika `BATCH_SIZE = 32`, bentuknya `[32, 3, 64, 64]` dan `[32]`: tiap batch berisi 32 gambar
dan 32 label, siap diberikan ke model. Kembalikan ke 1 bila ingin melanjutkan seperti di sini.

## Rekap

Kita sudah:

1. Mengunduh dataset kustom.
2. Memuatnya ke `Dataset` dengan `ImageFolder`, mengubahnya menjadi tensor dengan `data_transform`.
3. Membaginya menjadi batch dengan `DataLoader`.

Kita sudah pernah memakai ini dengan model, jadi jika mau, kamu bisa membangun CNN untuk mencari pola pada tensor gambar ini. Tetapi sekarang, kita anggap
**tidak ada** `ImageFolder`. Bagaimana kita memuat dataset gambar yang kompatibel dengan `DataLoader` dengan membuat sendiri versi dari kelas itu? Itu yang kita
bahas berikutnya.

## Ringkasan

- `DataLoader` membagi dataset menjadi batch dan bisa diiterasi. Berlaku untuk semua jenis data.
- `batch_size`, `num_workers`, dan `shuffle` adalah hyperparameter. Acak data latih, jangan acak data uji.
- Bentuk batch: `[batch_size, 3, 64, 64]` untuk gambar dan `[batch_size]` untuk label.
