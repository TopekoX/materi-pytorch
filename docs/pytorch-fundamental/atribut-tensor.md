# Atribut Tensor

## Learning objectives

- Mengetahui bahwa operasi antar tipe data berbeda kadang tetap berhasil.
- Mengambil informasi `dtype`, `shape`, dan `device` dari sebuah tensor.
- Membedakan atribut dan method.

## Tipe data berbeda: kadang tidak error

Pada materi sebelumnya kita mengalikan tensor `float16` dengan tensor `float32`, dan ternyata **berhasil**.
Ini salah satu "jebakan" di PyTorch dan deep learning: operasi yang kamu kira akan error karena tipe datanya
berbeda, ternyata tidak error.

```python
import torch

float_32_tensor = torch.tensor([3.0, 6.0, 9.0], dtype=torch.float32)
int_32_tensor = torch.tensor([3, 6, 9], dtype=torch.int32)
float_32_tensor * int_32_tensor
```

```text title="Output"
tensor([ 9., 36., 81.])
```

Hasil yang sama juga berhasil untuk `int64`. Nama lain untuk 64-bit integer adalah `torch.long`:

```python
long_tensor = torch.tensor([3, 6, 9], dtype=torch.long)
float_32_tensor * long_tensor
```

```text title="Output"
tensor([ 9., 36., 81.])
```

Jadi PyTorch ternyata cukup toleran. Meski begitu, saat melatih neural network yang besar,
kadang kamu tetap akan menemui error tipe data. Yang penting: sadari bahwa sebagian operasi
bisa error jika tipe data tensor tidak sesuai, dan kini kita tahu cara mengubah atau menentukan tipe datanya.

## Tiga informasi penting dari tensor

Sejalan dengan tiga error besar (dtype, shape, device salah), ada tiga atribut yang perlu sering dicek:

| Yang ingin diketahui | Atribut |
| --- | --- |
| Tipe data | `tensor.dtype` |
| Bentuk | `tensor.shape` |
| Perangkat (CPU atau GPU) | `tensor.device` |

```python
some_tensor = torch.rand(3, 4)
some_tensor
```

Isinya angka acak berukuran 3 x 4 (berbeda di setiap eksekusi).

```python
print(some_tensor)
print(f"Datatype of tensor: {some_tensor.dtype}")
print(f"Shape of tensor: {some_tensor.shape}")
print(f"Device tensor is on: {some_tensor.device}")
```

```text title="Output"
Datatype of tensor: torch.float32
Shape of tensor: torch.Size([3, 4])
Device tensor is on: cpu
```

(Angka acak pada baris pertama akan berbeda di setiap eksekusi.)

- `float32` adalah tipe data bawaan.
- Bentuknya `[3, 4]` karena kita memberi ukuran 3 x 4.
- Device-nya `cpu`: semua tensor yang kita buat berada di **CPU secara default**, kecuali kita
  menentukan sendiri. Cara memindahkan ke GPU akan dibahas nanti.

## `shape` dan `size()`

`some_tensor.size()` menghasilkan hal yang sama dengan `some_tensor.shape`. Bedanya:

- `shape` adalah **atribut** (tanpa tanda kurung).
- `size()` adalah **method/fungsi** (dengan tanda kurung).

Pada materi ini lebih sering dipakai `shape`, tetapi kamu mungkin juga menemui `size()`.
Ketiganya (`dtype`, `shape`, `device`) disebut **atribut tensor**.

## Latihan

- Buat tensor acak dengan `float16` (bukan `float32`) lalu cek atributnya.
- Sebagai bahan riset: cari cara mengubah device tempat tensor berada.

## Ringkasan

- Sebagian operasi antar tipe data berbeda tetap berhasil, tapi error tipe data tetap mungkin muncul.
- Cek `tensor.dtype`, `tensor.shape`, dan `tensor.device` saat menemui error.
- Tensor secara default berada di CPU.
