# Dataset Buatan Sendiri

## Learning objectives

- Memahami kapan perlu membuat kelas dataset sendiri.
- Mengetahui kelebihan dan kekurangannya.
- Mengenal `torch.utils.data.Dataset` sebagai kelas dasar.

Sejauh ini kita memuat data gambar dengan fungsi bawaan `ImageFolder`. Tetapi bagaimana jika `ImageFolder` tidak ada dan kita harus menulis fungsi pemuat
data sendiri? Walaupun ia memang ada, ini latihan yang bagus, karena suatu saat kamu akan menemui dataset yang **belum punya** fungsi pemuat siap pakai.

Maka kita tiru fungsi `ImageFolder` dengan membuat kelas pemuat data sendiri, agar bisa dipakai dengan `DataLoader` seperti sebelumnya.

## Yang kita inginkan

Kelas buatan kita harus bisa:

1. Memuat gambar dari berkas.
2. Mengambil nama kelas dari dataset sebagai **list**.
3. Mengambil kelas sebagai **dictionary** (nama kelas ke indeks integer).

Tujuannya: kelas yang mampu memuat data dari folder menjadi tensor dan bisa dipakai dengan `DataLoader`. Kamu bisa mengganti "gambar" dengan jenis data lain; polanya sama.

## Kelebihan dan kekurangan

**Kelebihan**

- Kamu bisa membuat dataset dari **hampir apa pun**, selama menulis kode pemuatnya dengan benar.
- Kamu tidak terbatas pada fungsi dataset bawaan PyTorch.

**Kekurangan**

- Walaupun bisa membuat dataset dari hampir apa pun, itu **tidak otomatis** berfungsi benar. Harus diuji secara menyeluruh, misalnya dengan melihat apakah model
  benar-benar berjalan dan apakah data dimuat sesuai harapan.
- Butuh **lebih banyak kode**, yang rentan terhadap kesalahan atau masalah performa. Fungsi yang masuk ke pustaka standar PyTorch atau pustaka domainnya sudah diuji berkali-kali
  dan lebih tepercaya. Kode kita bisa diuji sendiri, tetapi belum sekokoh itu.

Namun penting memahami cara membuat dataset kustom.

## Kelas dasar `Dataset`

Pada tingkat paling dasar di PyTorch ada `torch.utils.data.Dataset`, kelas abstrak yang merepresentasikan dataset. Banyak dataset bawaan PyTorch merupakan
*subclass*-nya, dan kita akan melakukan hal yang sama. Menurut dokumentasinya:

- Semua subclass **harus menimpa (*override*) `__getitem__`**, yaitu mengambil sampel untuk kunci tertentu.
- Subclass **boleh menimpa `__len__`** (ukuran dataset), yang dipakai oleh banyak implementasi sampler dan opsi bawaan `DataLoader`.

## Persiapan impor

```python
import os
import pathlib
import torch

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from typing import Tuple, Dict, List
```

- `os` dan `pathlib` untuk sistem berkas dan path.
- `PIL.Image` untuk membuka gambar.
- `Dataset` adalah kelas dasar, dan `transforms` untuk mengubah gambar menjadi tensor.
- `Tuple`, `Dict`, dan `List` dari modul `typing` untuk *type hint*.

Berikutnya kita menulis fungsi bantu untuk mengambil daftar kelas dan dictionary-nya dari sebuah direktori, lalu membuat kelas dataset-nya.

## Ringkasan

- Dataset kustom berguna saat tidak ada fungsi pemuat siap pakai, tetapi membutuhkan lebih banyak kode dan pengujian.
- Kelas dasarnya `torch.utils.data.Dataset`. Wajib menimpa `__getitem__`, dan sebaiknya juga `__len__`.
- Target: memuat gambar, mendapatkan daftar kelas, dan dictionary kelas ke indeks.
