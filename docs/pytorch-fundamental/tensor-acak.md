# Tensor Acak

## Learning objectives

- Membuat tensor acak dengan `torch.rand`.
- Memahami kenapa tensor acak penting pada neural network.
- Mengenal bentuk tensor untuk gambar.

## Penamaan scalar, vector, matrix, dan tensor

| Nama | Arti | Jumlah dimensi |
| --- | --- | --- |
| Scalar | Satu angka | 0 |
| Vector | Angka dengan arah (biasanya lebih dari satu angka) | 1 |
| Matrix | Tensor dua dimensi | 2 |
| Tensor | Bisa berapa pun dimensinya | Bebas |

Dalam kode dan paper machine learning, nama variabel untuk scalar dan vector biasanya **huruf kecil**
(misalnya `y`), sedangkan untuk matrix dan tensor biasanya **huruf kapital** (misalnya `X`, `MATRIX`, `TENSOR`).
Itu hanya kebiasaan penamaan yang umum ditemui.

## Kenapa tensor acak?

Cara banyak neural network belajar: mereka **dimulai dengan tensor berisi angka acak**, lalu
menyesuaikan angka-angka itu agar lebih baik merepresentasikan data.

```text
Mulai dengan angka acak
-> lihat data
-> perbarui angka acak
-> lihat data
-> perbarui angka acak
-> ...
```

Inilah inti cara kerja neural network. PyTorch membuat banyak tensor di balik layar, dan salah satu
caranya adalah lewat tensor acak.

## Membuat tensor acak

`torch.rand` membuat tensor acak dengan ukuran (*size* atau *shape*, keduanya berarti sama di PyTorch)
yang kita tentukan.

```python
import torch

random_tensor = torch.rand(3, 4)
random_tensor
```

Isinya angka acak yang berbeda di setiap eksekusi, sehingga tidak dicantumkan. Bagian yang pasti:

```python
random_tensor.shape, random_tensor.ndim
```

```text title="Output"
(torch.Size([3, 4]), 2)
```

`random_tensor` berukuran 3 x 4 (tiga baris, empat kolom), berisi angka acak (nilainya akan
berbeda setiap kali dijalankan), dan `ndim`-nya adalah **2**.

PyTorch menyesuaikan jumlah dimensi dengan ukuran yang kamu berikan. Contohnya:

- `torch.rand(1, 10, 10)` punya 3 dimensi.
- `torch.rand(10, 10, 10)` juga punya 3 dimensi, dengan 10 x 10 x 10 = 1000 elemen.

Tensor bisa punya ratusan ribu bahkan jutaan elemen, dan PyTorch mengurus banyak hal itu di balik layar.

Dokumentasi `torch.rand` ada di situs PyTorch. Di Colab, docstring juga bisa dimunculkan lewat tooltip.

## Tensor acak berbentuk gambar

Pada banyak kasus, gambar yang diubah menjadi tensor punya tiga dimensi: **tinggi**, **lebar**, dan
**channel warna** (merah, hijau, biru).

![Gambar sebagai tensor](../assets/images/image-tensor.svg)

```python
# ukuran: tinggi, lebar, channel warna
random_image_size_tensor = torch.rand(size=(224, 224, 3))
random_image_size_tensor.shape, random_image_size_tensor.ndim
```

```text title="Output"
(torch.Size([224, 224, 3]), 3)
```

Dengan merah, hijau, dan biru kita bisa membuat hampir warna apa pun. Representasi tensornya
sering kali memakai **channel warna di depan** (`[3, 224, 224]`), tapi kamu juga akan sering melihat
channel di akhir (`[224, 224, 3]`). Bentuk ini bisa dengan mudah ditukar di kode. Nilai tiap elemen
bergantung pada isi gambar. Di sini nilainya acak.

Intinya: hampir semua data bisa direpresentasikan sebagai tensor, dan salah satu cara umum
untuk gambar adalah format channel warna, tinggi, lebar (atau tinggi, lebar, channel).

## Latihan

Buat tensor acak dengan ukuran apa pun, misalnya `torch.rand(5, 10, 10)`, lalu lihat `shape` dan `ndim`-nya.

## Ringkasan

- Neural network mulai dari angka acak, lalu memperbaruinya berdasarkan data.
- `torch.rand(...)` membuat tensor acak. Jumlah dimensi mengikuti ukuran yang diberikan.
- Gambar umumnya berbentuk tinggi x lebar x 3 (channel warna), atau 3 x tinggi x lebar.
