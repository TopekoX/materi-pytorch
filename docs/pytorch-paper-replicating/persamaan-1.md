# Membedah Persamaan 1

## Learning objectives

- Memahami patch embedding, class token, dan position embedding.

## Rumusnya

$$\mathbf{z}_0 = [\mathbf{x}_\text{class};\, \mathbf{x}^1_p\mathbf{E};\, \cdots;\, \mathbf{x}^N_p\mathbf{E}] + \mathbf{E}_{pos}$$

Cara membacanya: kumpulkan class token dan semua patch embedding menjadi satu urutan (kurung siku), lalu tambahkan position embedding. Hasilnya, \(\mathbf{z}_0\), menjadi input encoder.

![Urutan class token dan patch embedding dijumlahkan dengan position embedding](../assets/images/vit-equation1.svg)

## Tiga bahannya

**1. Patch embedding** (\(\mathbf{x}^1_p\mathbf{E}\) sampai \(\mathbf{x}^N_p\mathbf{E}\))

Gambar dipotong menjadi N patch. Tiap patch diratakan, lalu dikalikan \(\mathbf{E}\), sebuah proyeksi linear yang bobotnya dipelajari. Hasilnya tiap patch menjadi vektor sepanjang D.

**2. Class token** (\(\mathbf{x}_\text{class}\))

Satu vektor tambahan yang bisa dipelajari, diletakkan **di depan** urutan. Di akhir model, vektor inilah yang dipakai untuk menentukan kelas.

**3. Position embedding** (\(\mathbf{E}_{pos}\))

Angka yang ditambahkan ke tiap posisi agar model tahu urutan patch. Posisi 0 untuk class token, posisi 1 untuk patch pertama, dan seterusnya.
Paper memakai versi 1D (nomor urut saja) karena versi 2D yang lebih rumit tidak memberi peningkatan berarti (lihat Appendix D).

## Dalam pseudocode

**Pseudocode** adalah kode tiruan: mirip kode, tetapi belum bisa dijalankan. Gunanya merencanakan sebelum menulis yang sebenarnya.

```python
# pseudocode
x_input = [class_token, image_patch_1, image_patch_2, ..., image_patch_N]
x_input = x_input + [class_token_pos, patch_1_pos, patch_2_pos, ..., patch_N_pos]
# x_input menjadi input Transformer encoder
```

## Latihan

Coba petakan persamaan 2, 3, dan 4 ke Figure 1 dengan cara yang sama. Petunjuk: MSA, MLP, dan LN masing-masing punya blok warna sendiri.

## Ringkasan

- Input encoder = (class token + patch embedding) dijumlahkan dengan position embedding.
