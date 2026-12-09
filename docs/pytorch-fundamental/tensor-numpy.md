# Tensor dan NumPy

## Learning objectives

- Mengonversi array NumPy menjadi tensor dengan `torch.from_numpy`.
- Mengonversi tensor menjadi array NumPy dengan `tensor.numpy()`.
- Memahami perbedaan tipe data bawaan dan hubungan memori kedua arah.

NumPy adalah library komputasi numerik ilmiah yang sangat populer di Python. Data sering sudah berbentuk
array NumPy, lalu ingin diolah dengan kemampuan deep learning PyTorch. Karena itu PyTorch menyediakan
fungsi untuk berpindah di antara keduanya:

- `torch.from_numpy(ndarray)`: NumPy array menjadi tensor PyTorch.
- `torch.Tensor.numpy()`: tensor PyTorch menjadi NumPy array.

## Jawaban latihan indexing

Dengan `x` berbentuk `(1, 3, 3)`: angka `9` didapat dengan `x[0][2][2]` (indeks 0 untuk kurung terluar, lalu
baris terbawah, lalu elemen terakhir). Untuk `3, 6, 9` (kolom terakhir) gunakan `x[:, :, 2]`.

## NumPy ke tensor

```python
import torch
import numpy as np

array = np.arange(1.0, 8.0)
tensor = torch.from_numpy(array)
array, tensor
```

```text title="Output"
(array([1., 2., 3., 4., 5., 6., 7.]),
 tensor([1., 2., 3., 4., 5., 6., 7.], dtype=torch.float64))
```

Perhatikan `dtype=torch.float64`. Tipe data bawaan NumPy adalah `float64`, sedangkan bawaan PyTorch
`float32`. `torch.from_numpy` mempertahankan tipe milik NumPy. Parameter `dtype=` tidak tersedia pada
`from_numpy`, jadi ubah dengan `.type`:

```python
torch.from_numpy(array).type(torch.float32).dtype
```

```text title="Output"
torch.float32
```

!!! warning "Perhatikan tipe data"
    Saat konversi dari NumPy ke PyTorch, tensor mengikuti `float64` milik NumPy kecuali kamu ubah.
    Ini bisa memunculkan masalah tipe data pada perhitungan tertentu.

### Mengubah array: tensor tidak ikut berubah

```python
array = array + 1
array, tensor
```

```text title="Output"
(array([2., 3., 4., 5., 6., 7., 8.]),
 tensor([1., 2., 3., 4., 5., 6., 7.], dtype=torch.float64))
```

`array + 1` membuat array baru, dan tensor tetap seperti semula. Menurut pembahasan, `from_numpy` menghasilkan
tensor baru di memori, jadi mengubah array asli tidak mengubah tensor.

## Tensor ke NumPy

```python
tensor = torch.ones(7)
numpy_tensor = tensor.numpy()
tensor, numpy_tensor
```

```text title="Output"
(tensor([1., 1., 1., 1., 1., 1., 1.]),
 array([1., 1., 1., 1., 1., 1., 1.], dtype=float32))
```

```python
numpy_tensor.dtype
```

```text title="Output"
dtype('float32')
```

Array NumPy hasilnya mengikuti tipe tensor (`float32`, bawaan PyTorch). Jadi tipe bawaan kedua library
berbeda, dan itu bisa menyebabkan error saat menghitung.

### Mengubah tensor: array tidak ikut berubah

```python
tensor = tensor + 1
tensor, numpy_tensor
```

```text title="Output"
(tensor([2., 2., 2., 2., 2., 2., 2.]),
 array([1., 1., 1., 1., 1., 1., 1.], dtype=float32))
```

Setelah ditambah 1, tensor berisi dua semua, tetapi `numpy_tensor` tetap tidak berubah. Keduanya tidak berbagi
memori dalam kasus ini.

## Bacaan lanjutan

Cari tutorial "PyTorch and NumPy" (misalnya seri *Warm-up: NumPy* untuk pemula di situs PyTorch).
Karena NumPy sangat umum, keduanya bekerja cukup baik bersama.

## Ringkasan

- `torch.from_numpy(array)` dan `tensor.numpy()` untuk berpindah di antara NumPy dan PyTorch.
- NumPy bawaannya `float64`, PyTorch `float32`: perhatikan tipe data saat berpindah.
- Pada contoh ini, mengubah salah satu sisi (dengan membuat nilai baru) tidak mengubah sisi lainnya.
