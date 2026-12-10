# Persiapan dan Device

## Learning objectives

- Menyiapkan notebook baru untuk bab ini.
- Mengimpor PyTorch dan menyiapkan kode device agnostic sejak awal.
- Mengingat peran pustaka domain untuk memuat data.

Intinya bab ini: kita sudah pernah memakai dataset bawaan, tetapi bagaimana memasukkan **datamu sendiri** ke PyTorch? Kamu ingin mengerjakan masalah
milikmu sendiri, menghadapi data yang belum pernah kamu pakai, dan perlu tahu cara membawanya ke PyTorch. Salah satu caranya adalah lewat dataset kustom.

Buat notebook baru di Google Colab (misalnya diberi nama sesuai bab), lalu beri judul dan tautan ke bahan acuan (buku daring dan notebook referensi).

## Pustaka domain

Tergantung masalahnya (visi, teks, audio, rekomendasi), lihat pustaka domain PyTorch yang sesuai untuk fungsi pemuat data yang sudah ada dan yang bisa
dikustomisasi. Untuk visi, kita memakai `torchvision`. Jika kamu mengerjakan masalah teks, langkahnya mirip: ada dataset di suatu tempat, dan kita ingin
membawanya ke PyTorch untuk membangun model.

## Impor dan device agnostic

```python
import torch
from torch import nn

# Catatan: bab ini membutuhkan PyTorch 1.10.0 atau lebih baru
torch.__version__
```

Versi yang tercetak bergantung pada lingkunganmu. Jika memakai Colab di kemudian hari, versinya mungkin lebih baru, dan itu tidak masalah.

Kita siapkan **kode device agnostic** sejak awal, karena itulah praktik terbaik di PyTorch: jika ada perangkat CUDA, model dan data memakainya.

```python
# Kode device agnostic
device = "cuda" if torch.cuda.is_available() else "cpu"
device
```

Pada Colab baru, hasilnya `'cpu'` secara bawaan. Untuk memakai GPU: **Runtime**, **Change runtime type**, **Hardware accelerator**, lalu pilih **GPU**.
Setelah runtime restart, jalankan ulang sel impor dan sel device, lalu `device` menjadi `'cuda'`. Colab Pro memberi GPU yang lebih cepat, tetapi tidak wajib
untuk mengikuti bab ini; versi gratis cukup. Untuk melihat GPU yang didapat, gunakan `!nvidia-smi`. Hasilnya bergantung pada GPU yang dialokasikan.

Memori GPU yang tersedia lebih dari cukup untuk masalah di bab ini.

## Ringkasan

- Dataset kustom adalah cara membawa data sendiri ke PyTorch.
- Pilih pustaka domain sesuai jenis data.
- Siapkan `device = "cuda" if torch.cuda.is_available() else "cpu"` di awal notebook.
