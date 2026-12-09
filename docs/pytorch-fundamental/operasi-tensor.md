# Operasi Tensor

## Learning objectives

- Mengenal operasi dasar pada tensor.
- Memakai operator Python dan fungsi bawaan PyTorch.

Neural network tersusun dari banyak fungsi matematika yang dijalankan PyTorch di balik layar.
Untuk menemukan pola pada angka-angka dalam dataset, neural network **menggabungkan** operasi-operasi ini:
mulai dari tensor berisi angka acak, lalu menerapkan kombinasi operasi untuk memanipulasi angka tersebut agar
mewakili dataset. Tidak harus semuanya dipakai. Kombinasi apa pun mungkin.

Operasi tensor mencakup:

- Penjumlahan
- Pengurangan
- Perkalian (ada dua jenis: *element-wise* dan perkalian matriks)
- Pembagian
- Perkalian matriks (dibahas di materi berikutnya)

## Penjumlahan

```python
import torch

tensor = torch.tensor([1, 2, 3])
tensor + 10
```

```text title="Output"
tensor([11, 12, 13])
```

Operator `+` bekerja seperti di Python biasa: angka 10 ditambahkan ke setiap elemen.

## Perkalian

```python
tensor * 10
```

```text title="Output"
tensor([10, 20, 30])
```

Karena hasilnya tidak ditugaskan ke variabel (*reassign*), `tensor` masih berisi `[1, 2, 3]`:

```python
tensor
```

```text title="Output"
tensor([1, 2, 3])
```

Jika ingin menyimpan hasilnya, tugaskan ulang, misalnya `tensor = tensor * 10`.

## Pengurangan

```python
tensor - 10
```

```text title="Output"
tensor([-9, -8, -7])
```

## Fungsi bawaan PyTorch

PyTorch juga punya fungsi bawaan, seperti `torch.mul` (singkatan dari *multiply*) dan `torch.add`:

```python
torch.mul(tensor, 10)
```

```text title="Output"
tensor([10, 20, 30])
```

```python
torch.add(tensor, 10)
```

```text title="Output"
tensor([11, 12, 13])
```

!!! tip "Pakai operator jika bisa"
    Hasilnya sama dengan operator Python (`*`, `+`, `-`). Jika perlu perkalian, penjumlahan, atau pengurangan
    biasa, operator lebih mudah dibaca dan dianjurkan. Jika menemukan `torch.mul`, mungkin ada alasan khusus
    di baliknya.

## Dua jenis perkalian

Ada dua jenis perkalian yang akan sering terdengar: **element-wise** (yang kita lakukan di atas) dan
**perkalian matriks**. Perkalian matriks dibahas di materi berikutnya.

## Latihan

Cari tahu: apa itu perkalian matriks? Jelajahi penjelasannya (misalnya di Math Is Fun atau Wikipedia),
lalu pikirkan bagaimana cara melakukannya di PyTorch.

## Ringkasan

- Operasi dasar: `+`, `-`, `*`, `/`, plus perkalian matriks.
- Operator Python bekerja pada setiap elemen tensor. Hasilnya tidak mengubah tensor asli kecuali ditugaskan ulang.
- Fungsi bawaan seperti `torch.mul` dan `torch.add` juga tersedia, tapi operator lebih dianjurkan.
