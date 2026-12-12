# Persiapan Notebook

## Learning objectives

- Menyiapkan notebook baru dengan GPU dan versi `torch` dan `torchvision` yang sesuai.
- Mengimpor kode dari bab Going Modular.
- Membuat fungsi `set_seeds`.

## Membuat notebook

Buka Google Colab, buat notebook baru, dan beri nama, misalnya `07_pytorch_experiment_tracking`. Beri judul di cell teks pertama dan tulis catatan pengantar:

> Machine learning sangat eksperimental. Experiment tracking membantu mencari tahu eksperimen mana yang layak diteruskan, yaitu dengan mencari tahu apa yang tidak berhasil. Di notebook ini
> kita melihat contoh pelacakan eksperimen secara terprogram.

Cantumkan juga sumber rujukan: versi buku online notebook ini, tempat bertanya (diskusi GitHub materi), dan bahan tambahan.

Pastikan **GPU aktif** di Colab (Runtime, Change runtime type, GPU). Mengganti runtime bisa memulai ulang sesi, jadi lakukan di awal.

## Versi torch dan torchvision

Bab ini memakai API `torchvision` yang lebih baru (multi-weight API), sehingga dibutuhkan:

- `torch` 1.12 atau lebih baru
- `torchvision` 0.13 atau lebih baru

Cek versinya:

```python
import torch
import torchvision
print(f"torch version: {torch.__version__}")
print(f"torchvision version: {torchvision.__version__}")
```

Versi yang tercetak bergantung pada lingkungan. Jika versimu sudah memenuhi syarat, lanjutkan. Jika belum, di notebook sumber ada blok kode yang memeriksa versi lalu memasang versi yang dibutuhkan
bila perlu (`try` untuk memeriksa, `except` untuk memasang). Setelah memasang, **restart runtime** agar versi baru terpakai, lalu jalankan lagi sel-sel di atas.

!!! note "Versi terbaru"
    Colab saat ini biasanya sudah membawa versi yang lebih baru dari syarat minimum itu, sehingga langkah pemasangan tidak diperlukan.

## Impor dan skrip going modular

Kita impor kebutuhan umum dan memakai skrip dari bab Going Modular alih-alih menulis ulang:

```python
import matplotlib.pyplot as plt
import torch
import torchvision

from torch import nn
from torchvision import transforms

# Pasang torchinfo jika belum ada
try:
    from torchinfo import summary
except:
    print("[INFO] Couldn't find torchinfo... installing it.")
    !pip install -q torchinfo
    from torchinfo import summary

# Coba impor skrip going_modular; jika belum ada, unduh dari GitHub
try:
    from going_modular.going_modular import data_setup, engine
except:
    print("[INFO] Couldn't find going_modular scripts... downloading them from GitHub.")
    !git clone https://github.com/mrdbourke/pytorch-deep-learning
    !mv pytorch-deep-learning/going_modular .
    !rm -rf pytorch-deep-learning
    from going_modular.going_modular import data_setup, engine
```

Skrip `engine.py` berisi semua fungsionalitas training yang sudah kita tulis. Nanti fungsi `train` di dalamnya kita ubah agar melacak eksperimen dengan TensorBoard
(kita sudah "melacaknya" dengan dictionary, tetapi kali ini TensorBoard).

## Kode device-agnostic dan set_seeds

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
device
```

Fungsi pembantu untuk mengatur seed agar hasil lebih bisa direproduksi:

```python
def set_seeds(seed: int = 42):
    """Mengatur seed acak untuk torch dan CUDA."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
```

Setelah ini, cukup panggil `set_seeds()` pada sel-sel berikutnya.

!!! warning "Jika notebook ditinggalkan"
    Jika kamu rehat lalu kembali, jalankan ulang sel persiapan ini dan pastikan versi `torch` dan `torchvision` masih memenuhi syarat. Kalau tidak, kode `torchvision` di bab ini bisa error.

## Ringkasan

- Pakai GPU, `torch` 1.12+ dan `torchvision` 0.13+.
- Skrip `going_modular` (`data_setup`, `engine`) dipakai ulang.
- `set_seeds()` mempermudah pengaturan seed.
