# Pustaka Computer Vision

## Learning objectives

- Mengenal pustaka domain PyTorch, terutama `torchvision`.
- Mengetahui fungsi `torchvision.datasets`, `models`, `transforms`, dan `torch.utils.data`.
- Mengimpor pustaka yang dibutuhkan bab ini.

Sebelum membuat model, kita kenali dulu pustaka computer vision di PyTorch. Mulailah dengan notebook baru (diberi nama
yang jelas, misalnya `03_pytorch_computer_vision`) dan beri judul serta tautan rujukan ke notebook referensi dan versi buku
materi.

## Pustaka domain PyTorch

PyTorch punya beberapa pustaka untuk domain tertentu:

| Pustaka | Untuk |
| --- | --- |
| **`torchvision`** | Computer vision (yang kita pakai di bab ini) |
| `torchaudio` | Audio |
| `torchtext` | Teks |
| `torchrec` | Sistem rekomendasi |
| `torchdata` | Pipeline data |
| `torchserve` | Menyajikan (*serving*) model PyTorch |

Jika ingin mendalami domain tertentu, dokumentasinya adalah tempat yang tepat. Di dokumentasi `torchvision` ada bagian
untuk mengubah dan menambah (*augmenting*) gambar, model beserta bobot terlatihnya, dataset, utilitas, dan operator.
Pada dasarnya computer vision berurusan dengan gambar, dan video pun diubah menjadi gambar.

## Modul yang akan dipakai

| Modul | Fungsi |
| --- | --- |
| `torchvision.datasets` | Dataset dan fungsi pemuat data untuk computer vision |
| `torchvision.models` | Model computer vision **terlatih** (*pretrained*): model yang sudah dilatih pada data visual dan punya bobot (pola) yang bisa kita manfaatkan untuk masalah kita. Dibahas di bab transfer learning |
| `torchvision.transforms` | Fungsi untuk memanipulasi data gambar agar cocok dipakai dengan model ML. Data harus disiapkan dulu, tidak bisa berupa gambar mentah; *transforms* mengubah gambar menjadi angka |
| `torch.utils.data.Dataset` | Kelas dasar dataset PyTorch, bila ingin membuat dataset sendiri dari data kustom. Bukan khusus untuk computer vision |
| `torch.utils.data.DataLoader` | Membuat *iterable* Python di atas sebuah dataset. Hampir selalu dipakai pada masalah PyTorch apa pun |

## Impor

```python
# Impor PyTorch
import torch
from torch import nn

# Impor torchvision
import torchvision
from torchvision import datasets
from torchvision import transforms
from torchvision.transforms import ToTensor

# Pustaka untuk visualisasi
import matplotlib.pyplot as plt

# Periksa versi
print(torch.__version__)
print(torchvision.__version__)
```

Versi yang tercetak bergantung pada lingkunganmu. Pastikan versinya cukup baru (di Colab biasanya sudah memadai).

`ToTensor` adalah salah satu transform yang paling sering muncul di computer vision. Menurut dokumentasi
`torchvision.transforms`, ia mengubah gambar PIL atau array NumPy menjadi tensor. Transform lain bisa digabungkan dengan
`Compose`. Saran: bacalah seluruh bagian dokumentasi `torchvision` sekitar 10 menit per bagian. Itu sekitar satu jam
membaca, tetapi akan sangat membantu membiasakan diri dengan dokumentasi PyTorch. Materi ini hanya pemicu semangat; banyak hal
akan kamu pelajari sendiri dari dokumentasi.

Matplotlib dipakai untuk visualisasi. Ingat motto penjelajah data: *visualize, visualize, visualize*, dan jadilah satu
dengan datanya.

## Ringkasan

- `torchvision` adalah pustaka domain PyTorch untuk computer vision.
- Modul utama: `datasets`, `models`, `transforms`, serta `torch.utils.data` (`Dataset`, `DataLoader`).
- `transforms.ToTensor` mengubah gambar menjadi tensor.
- Membaca dokumentasi sangat membantu.
