# Akses GPU

## Learning objectives

- Mengetahui beberapa cara mendapatkan GPU.
- Memeriksa akses GPU dari PyTorch.
- Menulis kode yang tidak bergantung pada device (*device agnostic code*).

GPU memberi komputasi angka yang lebih cepat berkat CUDA, perangkat keras Nvidia, dan PyTorch yang bekerja di
balik layar.

## Tiga cara mendapatkan GPU

| Cara | Keterangan |
| --- | --- |
| **Google Colab** | Paling mudah dan gratis. Ada juga Colab Pro dan Pro+ berbayar dengan GPU lebih cepat, memori lebih besar, dan runtime lebih lama. Seluruh materi ini bisa diselesaikan dengan versi gratis |
| **GPU sendiri** | Perlu setup dan investasi membeli GPU. Ada banyak panduan memilih GPU untuk deep learning |
| **Cloud computing** | Menyewa komputer di cloud, misalnya GCP (Google Cloud Platform), AWS (Amazon Web Services), atau Azure (Microsoft) |

Kelemahan Colab: harus dipakai lewat situs, tidak bisa dijalankan lokal. Kelebihannya: hampir tanpa setup,
dan koneksi antara PyTorch dan GPU Nvidia sudah diatur. Alur kerja yang disarankan: eksperimen kecil dan belajar
hal baru di Colab, lalu untuk eksperimen lebih besar pindah ke GPU sendiri atau cloud.

Untuk GPU sendiri atau cloud, driver GPU (CUDA) perlu dipasang. Lihat panduan setup di situs PyTorch
(*Get Started*, bagian *Start Locally* dan *Cloud Partners*). Materi ini fokus pada Colab.

## Mengaktifkan GPU di Colab

Pilih **Runtime > Change runtime type**, atur **Hardware accelerator** ke **GPU**, lalu **Save**.
Runtime akan restart dan tersambung ke instans Google Compute dengan GPU. Periksa dengan:

```
!nvidia-smi
```

Jenis GPU yang didapat bisa berbeda (pengguna Colab Pro mungkin memperoleh GPU yang lebih kuat, versi gratis
yang sedikit lebih lambat), tetapi tetap lebih cepat daripada CPU, yang merupakan bawaan Colab dan PyTorch.

## Memeriksa akses GPU dari PyTorch

```python
import torch

torch.cuda.is_available()
```

```text title="Output"
True
```

CUDA adalah antarmuka pemrograman Nvidia yang memungkinkan GPU dipakai untuk komputasi numerik. Hasil `True`
berarti PyTorch bisa memakai GPU. Jika tidak ada GPU, hasilnya `False`.

## Device agnostic code

Di mana pun PyTorch dijalankan, belum tentu ada GPU. Namun jika ada, kita ingin memakainya. Caranya dengan
variabel `device`:

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
device
```

```text title="Output"
'cuda'
```

Jika tidak ada GPU yang bisa dipakai PyTorch, nilainya `'cpu'`. Variabel `device` ini akan dipakai nanti.

Menghitung jumlah GPU:

```python
torch.cuda.device_count()
```

```text title="Output"
1
```

Ini tidak terlalu relevan sekarang karena kita memakai satu GPU. Tetapi pada eksperimen yang lebih besar bisa
ada lebih dari satu GPU, misalnya untuk menjalankan model berbeda di GPU berbeda.

!!! tip "Best practice"
    Karena PyTorch bisa berjalan di CPU maupun GPU, sebaiknya selalu menyiapkan kode yang tidak bergantung
    pada device: pakai GPU jika ada, jika tidak pakai CPU. Lihat bagian *Best Practices* pada dokumentasi
    *CUDA semantics* di situs PyTorch.

## Ringkasan

- Tiga cara mendapatkan GPU: Colab, GPU sendiri, cloud.
- `torch.cuda.is_available()` memeriksa akses GPU. `torch.cuda.device_count()` menghitung jumlahnya.
- Atur `device = "cuda" if torch.cuda.is_available() else "cpu"`.
