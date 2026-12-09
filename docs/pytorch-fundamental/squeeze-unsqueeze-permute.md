# Squeeze, Unsqueeze, Permute

## Learning objectives

- Menghapus dimensi bernilai 1 dengan `squeeze`.
- Menambah dimensi bernilai 1 dengan `unsqueeze`.
- Menukar urutan dimensi dengan `permute`.

!!! tip "Cara belajar method baru"
    Coba dulu, baru buka dokumentasi jika buntu. Salin contoh dari dokumentasi dan ketik sendiri, lalu cetak
    tiap perubahan agar terlihat apa yang terjadi (*visualize, visualize, visualize*). Lama-lama ini jadi insting.

## Squeeze

`torch.squeeze()` menghapus **semua dimensi bernilai 1** dari tensor.

```python
import torch

x = torch.arange(1., 10.)
x_reshaped = x.reshape(1, 9)
print(f"Previous tensor: {x_reshaped}")
print(f"Previous shape: {x_reshaped.shape}")

x_squeezed = x_reshaped.squeeze()
print(f"\nNew tensor: {x_squeezed}")
print(f"New shape: {x_squeezed.shape}")
```

```text title="Output"
Previous tensor: tensor([[1., 2., 3., 4., 5., 6., 7., 8., 9.]])
Previous shape: torch.Size([1, 9])

New tensor: tensor([1., 2., 3., 4., 5., 6., 7., 8., 9.])
New shape: torch.Size([9])
```

Satu pasang kurung siku hilang, dan nilainya tetap sama. Jika bentuknya `(1, 1, 9)`, semua dimensi 1 dihapus
dan hasilnya tetap `(9)`.

## Unsqueeze

`torch.unsqueeze(dim=...)` menambahkan dimensi bernilai 1 pada posisi `dim`. Di PyTorch, `dim` berarti
nomor dimensi (dimulai dari 0).

```python
print(f"Previous target: {x_squeezed}")
print(f"Previous shape: {x_squeezed.shape}")

x_unsqueezed = x_squeezed.unsqueeze(dim=0)
print(f"\nNew tensor: {x_unsqueezed}")
print(f"New shape: {x_unsqueezed.shape}")
```

```text title="Output"
Previous target: tensor([1., 2., 3., 4., 5., 6., 7., 8., 9.])
Previous shape: torch.Size([9])

New tensor: tensor([[1., 2., 3., 4., 5., 6., 7., 8., 9.]])
New shape: torch.Size([1, 9])
```

Dengan `dim=1`, dimensi tambahan muncul di posisi kedua, sehingga bentuknya `torch.Size([9, 1])`.
Setiap kali ada parameter seperti `dim`, coba ganti nilainya dan cetak hasilnya.

## Permute

`torch.permute` mengatur ulang urutan dimensi sesuai urutan yang diberikan. Hasilnya adalah sebuah **view**,
jadi berbagi memori dengan tensor asli.

Penggunaan yang umum adalah pada data gambar. Format yang sering dipakai: *tinggi, lebar, channel warna*
(merah, hijau, biru).

```python
x_original = torch.rand(size=(224, 224, 3))   # height, width, color channels

x_permuted = x_original.permute(2, 0, 1)       # color channels, height, width
print(f"Previous shape: {x_original.shape}")
print(f"New shape: {x_permuted.shape}")
```

```text title="Output"
Previous shape: torch.Size([224, 224, 3])
New shape: torch.Size([3, 224, 224])
```

(Ukuran 224 x 224 hanya contoh.) Angka `(2, 0, 1)` berarti: dimensi 2 (channel) jadi pertama, dimensi 0 (tinggi)
jadi kedua, dimensi 1 (lebar) jadi ketiga.

Karena `permute` menghasilkan view, `x_permuted` berbagi tempat di memori dengan `x_original`.

## Latihan

Ubah satu nilai di `x_original`, misalnya `x_original[0, 0, 0] = 0.5`, lalu lihat apakah nilai pada
`x_permuted` ikut berubah. Karena view berbagi memori, nilai yang bersesuaian di `x_permuted[0, 0, 0]` ikut berubah.

## Ringkasan

- `squeeze()` menghapus dimensi bernilai 1.
- `unsqueeze(dim)` menambah dimensi bernilai 1 di posisi `dim`.
- `permute(...)` menukar urutan dimensi dan menghasilkan view yang berbagi memori.
