# Indexing Tensor

## Learning objectives

- Memilih data dari tensor dengan indexing.
- Memakai tanda titik dua (`:`) untuk memilih semua isi sebuah dimensi.

Indexing di PyTorch mirip dengan indexing di NumPy. Ini sering menjadi hambatan awal saat bekerja dengan
tensor multidimensi.

## Tensor contoh

```python
import torch

x = torch.arange(1, 10).reshape(1, 3, 3)
x, x.shape
```

```text title="Output"
(tensor([[[1, 2, 3],
          [4, 5, 6],
          [7, 8, 9]]]),
 torch.Size([1, 3, 3]))
```

Bentuk `(1, 3, 3)`: kurung terluar berisi 1 elemen, yang berisi 3 baris, yang masing-masing berisi 3 angka.

## Indexing per dimensi

Indeks pertama memilih dimensi 0 (kurung terluar):

```python
x[0]
```

```text title="Output"
tensor([[1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]])
```

Indeks kedua memilih dimensi 1 (kurung tengah):

```python
x[0][0]      # sama dengan x[0, 0]
```

```text title="Output"
tensor([1, 2, 3])
```

Indeks ketiga memilih dimensi terakhir (kurung terdalam):

```python
x[0][0][0]
```

```text title="Output"
tensor(1)
```

Dipecah langkah demi langkah: `x[0]` memilih kurung terluar, `[0]` berikutnya memilih baris pertamanya,
dan `[0]` terakhir memilih elemen pertama dari baris itu.

!!! warning "Indeks di luar batas"
    `x[1, 1, 1]` error (*index 1 is out of bounds*), karena dimensi 0 hanya berukuran 1 sehingga hanya
    indeks 0 yang valid. Sementara `x[0, 1, 1]` menghasilkan `tensor(5)`.

## Memilih semua dengan `:`

Tanda titik dua memilih **semua** elemen pada sebuah dimensi.

```python
x[:, 0]
```

```text title="Output"
tensor([[1, 2, 3]])
```

Semua elemen dimensi 0, tetapi hanya indeks 0 dari dimensi 1. Contoh lain: semua nilai dimensi 0 dan 1,
tetapi hanya indeks 1 dari dimensi 2:

```python
x[:, :, 1]
```

```text title="Output"
tensor([[2, 5, 8]])
```

Semua nilai dimensi 0, tetapi hanya indeks 1 untuk dimensi 1 dan 2:

```python
x[:, 1, 1]
```

```text title="Output"
tensor([5])
```

Hasilnya sama dengan `x[0, 1, 1]`, hanya saja ada kurung siku tambahan karena tanda `:` mempertahankan dimensi
0.

Indeks 0 untuk dimensi 0 dan 1, semua nilai pada dimensi 2:

```python
x[0, 0, :]
```

```text title="Output"
tensor([1, 2, 3])
```

Hasilnya sama dengan `x[0, 0]`. Tanda `:` di akhir secara eksplisit berarti "ambil semua nilai pada
dimensi yang tersisa".

## Latihan

Dengan tensor `x` di atas:

1. Gunakan indexing untuk mengembalikan angka `9`.
2. Gunakan indexing untuk mengembalikan `3, 6, 9` (tiga angka di kolom terakhir).

## Ringkasan

- Setiap indeks (dipisahkan koma atau kurung berurutan) memilih satu dimensi, dimulai dari dimensi terluar.
- Indeks di luar ukuran dimensi menyebabkan error.
- `:` memilih semua elemen pada dimensi itu.
