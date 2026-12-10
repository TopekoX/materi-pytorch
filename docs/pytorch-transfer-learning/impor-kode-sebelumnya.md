# Mengimpor Kode Sebelumnya

## Learning objectives

- Memakai ulang skrip `going_modular` di notebook baru.
- Menyiapkan impor umum dan `torchinfo`.
- Mengatur kode device-agnostic.

Agar tidak menulis ulang semua kode dari beberapa bab terakhir, kita impor skrip yang sudah dibuat di bab Going Modular: `data_setup.py`, `engine.py`, `model_builder.py`, `utils.py`, dan lainnya.
Caranya, kita ambil (clone) repositori materi lalu pindahkan folder `going_modular` ke notebook.

## Impor umum

```python
# Impor yang sering dipakai
import matplotlib.pyplot as plt
import torch
import torchvision

from torch import nn
from torchvision import transforms

# Pasang torchinfo jika belum ada, lalu impor
try:
    from torchinfo import summary
except:
    print("[INFO] Couldn't find torchinfo... installing it.")
    !pip install -q torchinfo
    from torchinfo import summary

# Coba impor modul going_modular; jika belum ada, unduh dari GitHub
try:
    from going_modular.going_modular import data_setup, engine
except:
    # Ambil repositori, pindahkan folder going_modular, lalu hapus sisanya
    print("[INFO] Couldn't find going_modular scripts... downloading them from GitHub.")
    !git clone https://github.com/mrdbourke/pytorch-deep-learning
    !mv pytorch-deep-learning/going_modular .
    !rm -rf pytorch-deep-learning
    from going_modular.going_modular import data_setup, engine
```

- `torchinfo` memberi ringkasan model (bentuk keluaran dan jumlah parameter). Colab tidak menyertakannya secara bawaan, jadi dipasang dengan `pip` bila gagal diimpor.
- Blok `try`/`except` mencoba mengimpor skrip `going_modular`; jika tidak ada (di Colab baru pasti belum ada), repositori di-clone dan folder yang dibutuhkan dipindahkan ke direktori kerja.
- Dua skrip yang kita impor: `data_setup` (membuat DataLoader untuk data klasifikasi gambar) dan `engine` (`train_step`, `test_step`, dan `train`).
- Cara ini hanya salah satu cara mengambil skrip dari repositori GitHub ke notebook. Jika kamu bekerja di komputer lokal, semuanya bisa disiapkan sekali saja.

Setelah dijalankan, folder `going_modular` muncul di panel berkas. Kita bisa memakai `data_setup.create_dataloaders` dan `engine.train` langsung, tanpa menulis ulang.

## Kode device-agnostic

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
device
```

```text title="Output"
(bergantung pada lingkungan; 'cuda' jika GPU tersedia)
```

Pastikan notebook memakai GPU. Kamu bisa memeriksa jenis GPU dengan `!nvidia-smi`. Colab Pro cenderung memberi GPU yang lebih besar dan cepat daripada versi gratis, karena komputasi tidak gratis.

Jika kamu beristirahat lalu kembali ke notebook, jalankan ulang sel impor dan persiapan ini. Setelah itu kita siap untuk transfer learning. Berikutnya: mengambil data pizza, steak, dan sushi.

## Ringkasan

- Skrip `going_modular` diambil dari repositori GitHub dan diimpor, sehingga kode lama tidak ditulis ulang.
- `torchinfo` dipasang jika belum ada.
- Atur kode device-agnostic setiap memulai notebook baru.
