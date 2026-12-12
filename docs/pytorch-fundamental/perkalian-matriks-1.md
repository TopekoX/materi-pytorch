# Perkalian Matriks (1)

## Learning objectives

- Membedakan perkalian element-wise dan perkalian matriks (dot product).
- Memakai `torch.matmul`.
- Memahami kenapa fungsi bawaan PyTorch lebih cepat daripada *for loop*.

Ada dua cara utama melakukan perkalian pada neural network dan deep learning:

1. **Element-wise**: versi sederhana yang sudah kita lihat.
2. **Perkalian matriks**: kemungkinan besar **operasi tensor yang paling umum** di dalam neural network.

## Perkalian element-wise

Setiap elemen dikalikan dengan elemen yang bersesuaian (atau dengan angka tertentu). Misalnya `2 x 4 = 8`,
`2 x 0 = 0`, `2 x 1 = 2`, dan `2 x -9 = -18`.

![Perkalian element-wise dengan satu angka dan antara dua tensor](../assets/images/elementwise.svg)

## Perkalian matriks (dot product)

Perkalian matriks mengalikan sebuah matriks dengan matriks lain. Operasi ini juga disebut **dot product**
(simbolnya sebuah titik). Dua istilah itu dipakai bergantian.

![Contoh perkalian matriks](../assets/images/matmul-example.svg)

### Menghitung sampai lengkap

Matriks pada gambar adalah:

$$
A = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}
\qquad
B = \begin{bmatrix} 7 & 8 \\ 9 & 10 \\ 11 & 12 \end{bmatrix}
$$

`A` berukuran `2 x 3` dan `B` berukuran `3 x 2`, jadi hasilnya berukuran `2 x 2`: ada **empat** angka yang harus dihitung.
Aturannya selalu sama: angka di **baris ke-i, kolom ke-j** pada hasil didapat dari **baris ke-i matriks A** dan **kolom ke-j matriks B**.
Kalikan elemen yang bersesuaian, lalu jumlahkan.

**Langkah 1: baris 1 x kolom 1**, yaitu `[1, 2, 3]` dan `[7, 9, 11]`:

```text
1x7 + 2x9 + 3x11 = 7 + 18 + 33 = 58
```

**Langkah 2: baris 1 x kolom 2**, yaitu `[1, 2, 3]` dan `[8, 10, 12]`:

```text
1x8 + 2x10 + 3x12 = 8 + 20 + 36 = 64
```

**Langkah 3: baris 2 x kolom 1**, yaitu `[4, 5, 6]` dan `[7, 9, 11]`:

```text
4x7 + 5x9 + 6x11 = 28 + 45 + 66 = 139
```

**Langkah 4: baris 2 x kolom 2**, yaitu `[4, 5, 6]` dan `[8, 10, 12]`:

```text
4x8 + 5x10 + 6x12 = 32 + 50 + 72 = 154
```

Susun keempat angka itu di posisinya masing-masing, dan matriks hasilnya lengkap:

$$
A \cdot B = \begin{bmatrix} 58 & 64 \\ 139 & 154 \end{bmatrix}
$$

### Membuktikan dengan PyTorch

```python
import torch

A = torch.tensor([[1, 2, 3],
                  [4, 5, 6]])
B = torch.tensor([[7, 8],
                  [9, 10],
                  [11, 12]])

torch.matmul(A, B)
```

```text title="Output"
tensor([[ 58,  64],
        [139, 154]])
```

## Element-wise di PyTorch

```python
import torch

tensor = torch.tensor([1, 2, 3])
print(tensor, "*", tensor)
print("Equals:", tensor * tensor)
```

```text title="Output"
tensor([1, 2, 3]) * tensor([1, 2, 3])
Equals: tensor([1, 4, 9])
```

## Perkalian matriks di PyTorch

PyTorch menyediakan `torch.matmul` (singkatan dari *matrix multiplication*), juga bisa dipanggil lewat
`torch.mm`:

```python
torch.matmul(tensor, tensor)
```

```text title="Output"
tensor(14)
```

Kenapa 14, bukan `[1, 4, 9]`? Perbedaannya: setelah mengalikan elemen yang bersesuaian, hasilnya **dijumlahkan**:

```
1*1 + 2*2 + 3*3 = 1 + 4 + 9 = 14
```

Prinsip yang sama berlaku untuk tensor atau matriks yang lebih besar. Di sini kita memakai vector hanya
untuk contoh sederhana.

## Dengan tangan (for loop) vs `torch.matmul`

```python
%%time
value = 0
for i in range(len(tensor)):
    value += tensor[i] * tensor[i]
value
```

```text title="Output"
tensor(14)
```

```python
%%time
torch.matmul(tensor, tensor)
```

```text title="Output"
tensor(14)
```

Hasilnya sama, tapi waktunya berbeda. Pada percobaan ini, *for loop* memakan sekitar 1,9 milidetik
dan `torch.matmul` sekitar 252 mikrodetik, yaitu sekitar sepuluh kali lebih cepat, padahal tensornya hanya
tiga elemen. Waktu pada komputermu akan berbeda.

!!! tip "Pakai versi PyTorch untuk operasi lanjutan"
    Untuk operator dasar (`+`, `-`, `*`), operator Python biasanya yang terbaik. Tetapi untuk operasi
    seperti perkalian matriks, **pakailah fungsi PyTorch**, bukan *for loop*. Jika PyTorch sudah punya
    metodenya, kemungkinan besar itu versi yang dioptimalkan (*vectorized*, yaitu menghindari
    for loop). Bayangkan jika tensornya punya sejuta elemen.

## Latihan

Ganti beberapa angka pada `A` dan `B`, hitung hasilnya dengan tangan, cocokkan dengan `torch.matmul`, lalu baca penjelasan tambahan tentang
perkalian matriks (misalnya di Math Is Fun).

## Ringkasan

- Element-wise: kalikan elemen yang bersesuaian. Perkalian matriks (dot product): kalikan lalu jumlahkan.
- `torch.matmul` (atau `torch.mm`) melakukan perkalian matriks.
- Fungsi bawaan PyTorch jauh lebih cepat daripada menulis for loop sendiri.
