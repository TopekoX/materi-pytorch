# Menghitung Bentuk Input dan Output

## Learning objectives

- Menghitung bentuk input dan output layer patch embedding dengan tangan.

## Kenapa bentuk (shape) begitu penting?

Setiap layer menerima tensor dengan bentuk tertentu dan mengeluarkan tensor dengan bentuk tertentu. Kalau bentuk keluaran satu layer tidak cocok dengan masukan layer berikutnya, PyTorch akan error.
**Ketidakcocokan bentuk** adalah salah satu masalah paling sering di deep learning. Karena itu, saat mereplikasi, tentukan dulu bentuk yang diharapkan, baru menulis kode.

## Apa yang diharapkan paper

- **Input**: gambar 2D berbentuk \(H \times W \times C\).
- **Output**: urutan 1D berisi patch yang sudah diratakan, berbentuk \(N \times (P^2 \cdot C)\).

"Meratakan" artinya menjajarkan semua angka dalam satu patch menjadi satu baris panjang.

## Menghitung dengan kode

```python
height = 224         # H
width = 224          # W
color_channels = 3   # C
patch_size = 16      # P

# N = H x W / P^2
number_of_patches = int((height * width) / patch_size**2)

embedding_layer_input_shape = (height, width, color_channels)
embedding_layer_output_shape = (number_of_patches, patch_size**2 * color_channels)

print(f"Jumlah patch: {number_of_patches}")
print(f"Input (satu gambar 2D): {embedding_layer_input_shape}")
print(f"Output (urutan patch 1D): {embedding_layer_output_shape}")
```

```text title="Output"
Jumlah patch: 196
Input (satu gambar 2D): (224, 224, 3)
Output (urutan patch 1D): (196, 768)
```

Hitungannya:

- Jumlah patch: \(224 \times 224 / 16^2 = 50176 / 256 = 196\). Sama dengan kisi 14 x 14.
- Isi satu patch: \(16 \times 16 \times 3 = 768\) angka.

Angka **768** ini sama dengan hidden size D untuk ViT-Base di Table 1, padahal kita tidak menuliskannya langsung. Itu tanda pemahaman kita cocok dengan paper.

Perhatikan bahwa jumlah nilai tidak berubah: \(224 \times 224 \times 3 = 196 \times 768\). Kita hanya **menyusun ulang** gambar, dari bentuk kotak menjadi urutan.

!!! note
    Di rumus paper kanal warna ditulis paling belakang. PyTorch secara bawaan menaruhnya di depan: `[C, H, W]`.

## Ringkasan

- Satu gambar 224 x 224 x 3 menjadi urutan 196 vektor berukuran 768.
- Tentukan bentuk yang diharapkan sebelum menulis layer.
