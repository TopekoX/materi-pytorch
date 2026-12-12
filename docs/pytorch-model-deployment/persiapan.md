# Persiapan

## Learning objectives

- Menyiapkan versi library yang dibutuhkan.
- Mengimpor skrip dari bab Going Modular.
- Menulis kode yang tidak bergantung pada jenis perangkat.

## Notebook

Buat notebook baru di Google Colab, misalnya bernama `09_pytorch_model_deployment`. Jika ada pertanyaan selama belajar, biasakan membaca docstring, mencari di dokumentasi,
atau bertanya di forum PyTorch dan halaman diskusi GitHub.

## Memeriksa versi

Bab ini butuh `torch` minimal 1.12 dan `torchvision` minimal 0.13.

```python
try:
    import torch
    import torchvision
    assert int(torch.__version__.split(".")[1]) >= 12, "torch version should be 1.12+"
    assert int(torchvision.__version__.split(".")[1]) >= 13, "torchvision version should be 0.13+"
    print(f"torch version: {torch.__version__}")
    print(f"torchvision version: {torchvision.__version__}")
except:
    print("[INFO] torch/torchvision versions not as required, installing nightly versions.")
    !pip3 install -U torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu113
    import torch
    import torchvision
    print(f"torch version: {torch.__version__}")
    print(f"torchvision version: {torchvision.__version__}")
```

Blok `try` mencoba mengimpor lalu memeriksa versinya dengan `assert`. Kalau gagal, blok `except` memasang versi yang lebih baru. Tanda `!` berarti perintah dijalankan di terminal, bukan di Python.

!!! note "Versi yang lebih baru"
    Pemeriksaan di atas hanya melihat angka kedua dari nomor versi, sesuai versi saat materi ini disusun. Pada `torch` 2.x, pemeriksaan itu bisa gagal walaupun versinya lebih baru.
    Dalam kondisi tersebut blok instalasi tidak diperlukan; cukup `import torch` dan `import torchvision` seperti biasa.

## Import dan skrip dari Going Modular

```python
import matplotlib.pyplot as plt
import torch
import torchvision
from torch import nn
from torchvision import transforms

try:
    from torchinfo import summary
except:
    print("[INFO] Couldn't find torchinfo... installing it.")
    !pip install -q torchinfo
    from torchinfo import summary

try:
    from going_modular.going_modular import data_setup, engine
    from helper_functions import download_data, set_seeds, plot_loss_curves
except:
    print("[INFO] Couldn't find going_modular or helper_functions scripts... downloading them from GitHub.")
    !git clone https://github.com/mrdbourke/pytorch-deep-learning
    !mv pytorch-deep-learning/going_modular .
    !mv pytorch-deep-learning/helper_functions.py .
    !rm -rf pytorch-deep-learning
    from going_modular.going_modular import data_setup, engine
    from helper_functions import download_data, set_seeds, plot_loss_curves
```

| Nama | Gunanya |
|---|---|
| `data_setup` | Membuat DataLoader |
| `engine` | Fungsi training dan testing |
| `download_data` | Mengunduh dan mengekstrak data |
| `set_seeds` | Menyetel seed acak |
| `plot_loss_curves` | Menggambar kurva loss dan akurasi |

Keuntungan memakai skrip: kita tidak perlu menulis ulang fungsi yang sama di setiap notebook.

## Device-agnostic

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
device
```

`device` bernilai `"cuda"` jika ada GPU, dan `"cpu"` jika tidak.

## Ringkasan

- Siapkan `torch`, `torchvision`, dan `torchinfo`.
- Pakai ulang skrip `going_modular` dan `helper_functions`.
- Tentukan `device` sekali, lalu pakai di seluruh notebook.
