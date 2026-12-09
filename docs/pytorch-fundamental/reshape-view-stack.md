# Reshape, View, dan Stack

## Learning objectives

- Mengubah bentuk tensor dengan `reshape` dan `view`.
- Memahami bahwa `view` berbagi memori dengan tensor asli.
- Menumpuk tensor dengan `torch.stack`.

Shape mismatch adalah salah satu masalah paling umum di machine learning dan deep learning. Beberapa method
berikut dipakai untuk mengubah bentuk atau dimensi tensor:

| Method | Fungsi |
| --- | --- |
| `torch.reshape(input, shape)` | Mengubah tensor menjadi bentuk yang ditentukan |
| `tensor.view(shape)` | Mengembalikan *view* tensor dengan bentuk lain, **dengan memori yang sama** |
| `torch.stack(tensors, dim=0)` | Menggabungkan beberapa tensor secara bertumpuk di dimensi baru (ada juga `vstack` dan `hstack`) |
| `torch.squeeze()` | Menghapus semua dimensi bernilai 1 |
| `torch.unsqueeze()` | Menambahkan dimensi bernilai 1 |
| `torch.permute()` | Mengembalikan view dengan urutan dimensi ditukar |

`squeeze`, `unsqueeze`, dan `permute` dibahas di materi berikutnya.

!!! note "Colab di-reset setelah jeda"
    Jika Colab ditinggal beberapa jam, statusnya direset dan variabel hilang (muncul `NameError`). Untuk kembali,
    pilih **Restart and run all**. Atau gunakan **Run before** untuk menjalankan semua sel sebelum sel aktif.
    Karena error yang sengaja ditinggalkan akan menghentikan proses, jalankan sel-sel setelah sel error.

## Tensor contoh

```python
import torch

x = torch.arange(1., 10.)
x, x.shape
```

```text title="Output"
(tensor([1., 2., 3., 4., 5., 6., 7., 8., 9.]), torch.Size([9]))
```

## Reshape

Bentuk baru harus **kompatibel** dengan jumlah elemen aslinya. Menambah satu dimensi:

```python
x_reshaped = x.reshape(1, 9)
x_reshaped, x_reshaped.shape
```

```text title="Output"
(tensor([[1., 2., 3., 4., 5., 6., 7., 8., 9.]]), torch.Size([1, 9]))
```

Bentuk `(1, 7)` atau `(2, 9)` tidak bisa karena jumlah elemennya tidak cocok:

```
RuntimeError: shape '[1, 7]' is invalid for input of size 9
```

`(2, 9)` butuh 18 elemen, padahal hanya ada 9. Menaruh dimensi tambahan di sisi lain:

```python
x.reshape(9, 1).shape
```

```text title="Output"
torch.Size([9, 1])
```

Dengan 10 elemen (`torch.arange(1., 11.)`) bentuk `(5, 2)` bisa, karena 5 x 2 = 10. Dengan 12 elemen, `(3, 4)` bisa.
Tapi tensor 9 elemen tidak bisa dijadikan `(2, 4)`.

## View

`view` mirip `reshape`:

```python
z = x.view(1, 9)
z, z.shape
```

```text title="Output"
(tensor([[1., 2., 3., 4., 5., 6., 7., 8., 9.]]), torch.Size([1, 9]))
```

Bedanya, **`z` berbagi memori dengan `x`**. Jadi mengubah `z` ikut mengubah `x`:

```python
z[:, 0] = 5
z, x
```

```text title="Output"
(tensor([[5., 2., 3., 4., 5., 6., 7., 8., 9.]]),
 tensor([5., 2., 3., 4., 5., 6., 7., 8., 9.]))
```

## Stack

`torch.stack` menerima daftar tensor dan menggabungkannya di dimensi baru (bawaannya `dim=0`):

```python
x_stacked = torch.stack([x, x, x, x], dim=0)
x_stacked.shape
```

```text title="Output"
torch.Size([4, 9])
```

Dengan `dim=1`, tensor ditumpuk dengan susunan lain:

```python
torch.stack([x, x, x, x], dim=1).shape
```

```text title="Output"
torch.Size([9, 4])
```

`dim=2` tidak bisa, karena bentuk asli `x` tidak kompatibel dengan dimensi itu. Cara terbaik memahaminya adalah
mencoba nilai `dim` yang berbeda. `vstack` dan `hstack` tersedia juga untuk dicoba.

## Latihan

Pelajari `torch.squeeze` dan `torch.unsqueeze`, lalu coba pakai. Penggunaannya mirip `reshape`, `view`, dan `stack`.

## Ringkasan

- `reshape` dan `view` mengubah bentuk, dengan syarat jumlah elemen kompatibel.
- `view` berbagi memori dengan tensor asli.
- `torch.stack` menumpuk tensor di dimensi baru, diatur dengan `dim`.
