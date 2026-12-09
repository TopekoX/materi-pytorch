# Apa itu Tensor

## Learning objectives

- Memahami bahwa tensor adalah representasi angka dari data.
- Memahami alur input, tensor, neural network, tensor output, lalu hasil yang dipahami manusia.

## Alur data

![Alur neural network](../assets/images/neural-network-flow.svg)

Data awal pada gambar ini adalah data tidak terstruktur: gambar, teks, dan suara.
Ketiganya belum tentu masuk sekaligus. Satu neural network bisa dikhususkan untuk gambar,
satu lagi untuk teks, dan satu lagi untuk suara. Bidang ini memang bergerak ke arah neural network yang
mampu menangani ketiga jenis input sekaligus, tapi di materi ini kita mulai dari yang kecil:
neural network yang berfokus pada satu jenis data. Prinsipnya tetap sama.

## Jadi, apa itu tensor?

Angka-angka pada gambar di atas adalah **tensor**. Sebuah tensor bisa berupa hampir apa saja:
hampir semua representasi angka. Selain komponen neural network, **`torch.tensor` adalah blok bangunan
paling mendasar di PyTorch**, dan kita akan sangat sering memakainya.

Alurnya:

1. Ada data input.
2. Data di-*encode* menjadi angka, yaitu menjadi tensor. Bentuk tensornya bergantung pada masalah yang dikerjakan.
3. Tensor masuk ke neural network, yang melakukan operasi matematika pada tensor itu. Banyak operasi
   tersebut dikerjakan PyTorch di balik layar, dan kita menulis kode untuk menjalankan operasinya.
4. Neural network (buatan sendiri atau yang sudah ada) mengeluarkan tensor lain yang mirip dengan input,
   tetapi sudah dimanipulasi sesuai cara kita memprogramnya.
5. Tensor output diubah menjadi sesuatu yang bisa dipahami manusia.

## Contoh: klasifikasi gambar

Misalkan kita membangun model klasifikasi gambar untuk menentukan apakah sebuah foto ramen atau spaghetti:

- Input: gambar.
- Gambar diubah menjadi angka yang diwakili tensor. Bisa jadi ada banyak tensor: 10.000 gambar,
  sejuta gambar, atau, bagi perusahaan seperti Google atau Facebook, 300 juta sampai satu miliar gambar.
- Tensor-tensor itu masuk ke neural network, yang melakukan operasi matematika dan mengeluarkan tensor.
- Tensor output diubah menjadi sesuatu yang kita pahami (ramen atau spaghetti).

Prinsipnya tetap sama berapa pun jumlah datanya.

## Ringkasan

- Tensor = representasi angka dari data, dan blok bangunan paling mendasar di PyTorch.
- Data diubah menjadi tensor, diproses neural network, lalu output (juga tensor) diubah kembali menjadi
  sesuatu yang dipahami manusia.
