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

## Perkalian matriks (dot product)

Perkalian matriks mengalikan sebuah matriks dengan matriks lain. Operasi ini juga disebut **dot product**
(simbolnya sebuah titik). Dua istilah itu dipakai bergantian.

![Contoh perkalian matriks](../assets/images/matmul-example.svg)

Cara mendapat angka `58`: ambil baris pertama matriks kiri dan kolom pertama matriks kanan,
kalikan elemen yang bersesuaian lalu jumlahkan:
`1 x 7 + 2 x 9 + 3 x 11 = 7 + 18 + 33 = 58`. Lakukan hal yang sama untuk setiap pasangan baris dan kolom
sampai seluruh matriks hasil terisi. Tantangan yang bagus: mereproduksi contoh ini dengan kode PyTorch.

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

Reproduksi contoh perkalian matriks pada gambar di atas dengan PyTorch, lalu baca penjelasan tambahan tentang
perkalian matriks (misalnya di Math Is Fun).

## Ringkasan

- Element-wise: kalikan elemen yang bersesuaian. Perkalian matriks (dot product): kalikan lalu jumlahkan.
- `torch.matmul` (atau `torch.mm`) melakukan perkalian matriks.
- Fungsi bawaan PyTorch jauh lebih cepat daripada menulis for loop sendiri.
