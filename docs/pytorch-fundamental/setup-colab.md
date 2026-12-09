# Setup Google Colab

## Learning objectives

- Menyiapkan notebook di Google Colab untuk menulis kode PyTorch.
- Mengaktifkan GPU di Colab.
- Memverifikasi PyTorch sudah terpasang.

Cara yang disarankan untuk mengikuti materi ini adalah **menulis kode sambil belajar**, dan cara termudah
untuk memulainya adalah **Google Colab**. Seluruh materi bisa dijalankan lewat Colab. Menjalankan
secara lokal juga bisa (lihat bagian akhir).

## Membuat notebook

1. Buka `colab.research.google.com`. Di sana ada panduan, misalnya *Overview of Colaboratory features*,
   jika ingin mengenal Colab lebih jauh.
2. Buat notebook baru. Untuk setiap modul, buat satu notebook baru. Contoh nama untuk modul pertama:
   `00_pytorch_fundamentals`.
3. Klik **Connect** untuk mendapat ruang menulis kode Python.
4. Coba tulis kode lalu tekan **Shift + Enter** untuk menjalankannya:

```python
print("Hello, I'm excited to learn PyTorch")
```

```text title="Output"
Hello, I'm excited to learn PyTorch
```

!!! note "Versi gratis dan berbayar"
    Colab punya versi gratis dan berbayar (Pro). Versi berbayar biasanya mendapat GPU yang lebih bagus,
    tetapi **versi gratis cukup** untuk menyelesaikan materi ini. Harga bisa berbeda tergantung negara.

## Mengaktifkan GPU

Di menu **Runtime**, pilih **Change runtime type**, lalu pada *Hardware accelerator* pilih **GPU** dan simpan.
Pilihan lainnya adalah CPU dan TPU. Materi ini berfokus pada GPU.

Kode yang berjalan di GPU jauh lebih cepat, terutama untuk deep learning (akan dilihat nanti).
Untuk memastikan GPU tersedia, jalankan:

```python
!nvidia-smi
```

Perintah ini menampilkan GPU yang bisa dipakai. Pengguna versi gratis mendapat GPU gratis,
hanya saja biasanya tidak secepat GPU di versi berbayar.

## Cell kode dan cell teks

Notebook Colab terdiri dari **cell kode** dan **cell teks**. Kita bisa menambahkan keduanya dari toolbar.
Cell teks ditulis dengan Markdown, misalnya judul dan tautan ke notebook rujukan. Sebuah cell kode bisa
diubah menjadi cell teks dengan pintasan keyboard di menu Colab.

Ide yang baik: beri judul pada notebook di cell teks pertama, lalu tautkan ke notebook rujukan di buku online
materi ini. Jika ada pertanyaan tentang isi notebook, ajukan lewat diskusi GitHub materi.

## Memverifikasi PyTorch

Colab sudah memasang PyTorch dan banyak paket data science umum lainnya. Cek dengan:

```python
import torch
print(torch.__version__)
```

Paket lain yang umum dipakai juga sudah tersedia:

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
```

Pada contoh ini, versi PyTorch yang muncul adalah `1.10.0+cu111`. Bagian `cu111` berarti
versi CUDA 11.1. Kebutuhan minimal materi saat itu adalah PyTorch 1.10 dengan CUDA 11.3.
Jika versi yang kamu dapat jauh lebih baru, mungkin ada kode yang perlu disesuaikan.

!!! info "CUDA"
    CUDA toolkit adalah platform pemrograman dari Nvidia yang memungkinkan kode PyTorch berjalan di GPU Nvidia,
    seperti GPU yang tersedia di Colab.

## Menjalankan secara lokal

Kalau ingin menjalankan di komputer sendiri, ikuti dokumentasi instalasi di
[pytorch.org](https://pytorch.org/get-started/locally/) (lihat juga halaman [Prasyarat](../getting-started/index.md)).
Jika ingin mulai secepat mungkin, Colab adalah pilihan yang paling disarankan.

## Ringkasan

- Gunakan Google Colab: buat notebook, klik Connect, jalankan dengan Shift + Enter.
- Aktifkan GPU lewat Runtime, Change runtime type, lalu cek dengan `!nvidia-smi`.
- Verifikasi dengan `import torch` dan `print(torch.__version__)`.
