# Tipe Data Tensor

## Learning objectives

- Mengenal tiga parameter penting saat membuat tensor: `dtype`, `device`, dan `requires_grad`.
- Memahami arti presisi 32-bit dan 16-bit.
- Mengonversi tipe data tensor.
- Mengenal tiga error yang paling sering muncul di PyTorch.

## Tiga parameter penting

```python
import torch

float_32_tensor = torch.tensor([3.0, 6.0, 9.0],
                               dtype=None,           # tipe data
                               device=None,          # perangkat tempat tensor berada
                               requires_grad=False)  # apakah gradien dilacak
float_32_tensor
```

```text title="Output"
tensor([3., 6., 9.])
```

```python
float_32_tensor.dtype
```

```text title="Output"
torch.float32
```

Walaupun `dtype=None`, hasilnya `torch.float32`. Itu karena tipe data bawaan PyTorch adalah `float32`.
Jika diubah menjadi `dtype=torch.float16`, tipenya menjadi `float16`.

| Parameter | Arti |
| --- | --- |
| `dtype` | Tipe data tensor, misalnya `torch.float32` atau `torch.float16` |
| `device` | Perangkat tempat tensor berada, bawaannya CPU. Bisa diubah ke `"cuda"` (GPU) |
| `requires_grad` | Apakah PyTorch melacak gradien tensor saat operasi numerik (belum dibahas) |

Pada praktiknya kamu tidak selalu mengisi semuanya, karena PyTorch banyak membuat tensor di balik layar.

## Tipe data yang tersedia

Daftar tipe data ada di bagian paling atas dokumentasi `torch.Tensor`: 32-bit floating point,
64-bit floating point, 16-bit floating point, kompleks, dan seterusnya. Yang paling sering dipakai:

- **32-bit floating point** (`torch.float32`), disebut juga *single precision*.
- **16-bit floating point** (`torch.float16`), disebut juga *half precision*.

### Apa arti presisi?

Dalam ilmu komputer, presisi adalah ukuran seberapa detail sebuah angka dinyatakan. Biasanya diukur dalam bit.
Angka 32 atau 16 menyatakan seberapa banyak detail yang dipakai untuk menyimpan satu angka di memori komputer.

- Default-nya `float32`, yang memakai ruang memori tertentu.
- Jika kamu rela mengorbankan sebagian detail (16-bit), komputasi bisa **lebih cepat** karena angkanya
  memakai memori lebih sedikit.
- Jika butuh presisi lebih tinggi, bisa naik ke 64-bit.

Bacaan tambahan: *precision in computing*, tentang cara komputer menyimpan angka.

## Tiga error yang paling sering muncul

!!! warning "Tiga masalah besar di PyTorch dan deep learning"
    1. Tensor **tidak bertipe data yang benar** (*wrong dtype*).
    2. Tensor **tidak berbentuk yang benar** (*wrong shape*): akan terlihat saat perkalian matriks jika bentuk dua tensor tidak cocok.
    3. Tensor **tidak berada di perangkat yang benar** (*wrong device*): misalnya satu tensor di GPU dan satu lagi di CPU.

Karena itu penting mengenal parameter `dtype` dan `device`, dan nanti juga `shape`.
Terkait device: GPU membuat komputasi lebih cepat (nanti kita lihat cara menulis kode yang tidak bergantung
pada device). Operasi antara dua tensor di device berbeda akan memunculkan error.

## Mengonversi tipe data

Gunakan `.type(...)`:

```python
float_16_tensor = float_32_tensor.type(torch.float16)
float_16_tensor
```

```text title="Output"
tensor([3., 6., 9.], dtype=torch.float16)
```

`torch.half` sama dengan `torch.float16`. Ini salah satu cara mengatasi masalah
"tensor tidak bertipe data yang benar".

## Latihan

- Buka dokumentasi `torch.tensor` dan cari tahu lebih banyak tentang `dtype`, `device`, dan `requires_grad`.
- Buat tensor dengan beberapa tipe data berbeda.
- Coba kalikan dua tensor yang tipe datanya berbeda, misalnya `float_16_tensor * float_32_tensor`,
  dan lihat apa yang terjadi.

## Ringkasan

- Tipe data bawaan: `torch.float32`. Ubah dengan `dtype=` saat membuat tensor, atau dengan `.type(...)` setelahnya.
- 32-bit = *single precision*, 16-bit = *half precision*: presisi lebih rendah berarti memori lebih sedikit dan komputasi lebih cepat.
- Tiga error umum: dtype salah, shape salah, device salah.
