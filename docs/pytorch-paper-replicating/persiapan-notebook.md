# Persiapan Notebook

## Learning objectives

- Menyiapkan notebook di Google Colab.
- Mengimpor kode dari bab-bab sebelumnya.
- Memahami kode yang *device agnostic*.

## Membuat notebook

1. Buka [Google Colab](https://colab.research.google.com) dan buat notebook baru, misalnya `08_pytorch_paper_replicating`.
2. Aktifkan GPU: menu **Runtime > Change runtime type**, lalu pilih GPU.
3. Tulis di sel teks tujuan notebook ini: **mengubah paper riset menjadi kode yang bisa dipakai**.

!!! note "Versi"
    Diperlukan `torch` 1.12 ke atas dan `torchvision` 0.13 ke atas. Versi Colab saat ini umumnya sudah lebih baru.

## Impor pustaka dan skrip

Di bab Going Modular kita menyimpan kode yang sering dipakai ke berkas `.py`. Sekarang manfaatnya terasa: tinggal diimpor, tidak perlu ditulis ulang.

```python
import matplotlib.pyplot as plt
import torch
import torchvision
from torch import nn
from torchvision import transforms

# Pasang torchinfo jika belum ada
try:
    from torchinfo import summary
except ImportError:
    !pip install -q torchinfo
    from torchinfo import summary

# Unduh skrip going_modular dan helper_functions jika belum ada
try:
    from going_modular.going_modular import data_setup, engine
    from helper_functions import download_data, set_seeds, plot_loss_curves
except ImportError:
    !git clone https://github.com/mrdbourke/pytorch-deep-learning
    !mv pytorch-deep-learning/going_modular .
    !mv pytorch-deep-learning/helper_functions.py .
    !rm -rf pytorch-deep-learning
    from going_modular.going_modular import data_setup, engine
    from helper_functions import download_data, set_seeds, plot_loss_curves
```

Penjelasan:

- Pola `try` / `except` berarti: **coba** impor; kalau gagal, pasang atau unduh dulu, lalu impor lagi. Dengan begitu sel ini aman dijalankan berulang.
- Tanda `!` di Colab menjalankan perintah terminal, bukan kode Python.
- `torchinfo` dipakai untuk menampilkan ringkasan model: bentuk input dan output tiap layer serta jumlah parameternya.

Fungsi yang kita pakai ulang:

| Nama | Kegunaan |
|---|---|
| `data_setup.create_dataloaders` | Membuat DataLoader dari folder gambar |
| `engine.train` | Loop training dan testing |
| `download_data` | Mengunduh dan mengekstrak data |
| `set_seeds` | Mengunci angka acak agar hasil lebih konsisten |
| `plot_loss_curves` | Menggambar kurva loss dan akurasi |

!!! warning
    `git clone` mengambil kode dari internet yang lalu dijalankan di notebook. Pakai hanya repositori yang kamu percaya.

## Kode device agnostic

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
device
```

**Device agnostic** artinya kode tidak bergantung pada perangkat tertentu: memakai GPU (`cuda`) bila ada, kalau tidak memakai CPU. Dengan GPU aktif, hasilnya `'cuda'`.

## Ringkasan

- Aktifkan GPU, impor pustaka, dan pakai ulang skrip `going_modular`.
- Variabel `device` menentukan tempat komputasi.
