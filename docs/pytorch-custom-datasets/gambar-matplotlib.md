# Gambar dengan Matplotlib

## Learning objectives

- Mengubah gambar PIL menjadi array NumPy.
- Menampilkan gambar dengan matplotlib dan membaca bentuknya.
- Mengenali urutan dimensi gambar (kanal warna di akhir pada PIL dan matplotlib).

Matplotlib adalah salah satu pustaka data science paling mendasar, dan kamu akan menemukannya di mana-mana. Jadi penting tahu cara memplot gambar dan data dengannya.
Trik yang belum dijelaskan sebelumnya: matplotlib butuh **array**, jadi gambar PIL harus diubah dulu dengan NumPy.

## Kodenya

```python
import numpy as np
import matplotlib.pyplot as plt

# Ubah gambar menjadi array
img_as_array = np.asarray(img)

# Plot gambar dengan matplotlib
plt.figure(figsize=(10, 7))
plt.imshow(img_as_array)
plt.title(f"Image class: {image_class} | Image shape: {img_as_array.shape} -> [height, width, color_channels]")
plt.axis(False);
```

- `img` adalah gambar yang sama dengan yang dibuka memakai PIL di sub-bab sebelumnya.
- `np.asarray(img)` mengubahnya menjadi array angka.
- `plt.imshow` menampilkan array tersebut. Judul memuat nama kelas dan bentuk gambar.
- Bentuk gambar adalah hal penting untuk diperhatikan saat menjelajahi dataset, karena salah satu error terbesar di machine learning adalah
  ketidakcocokan bentuk. Jika kita tahu bentuk data, kita tahu bentuk apa yang dibutuhkan layer model dan data lainnya.

## Membaca bentuknya

Bentuk array berupa `(tinggi, lebar, 3)`. Maknanya:

- Dimensi pertama dan kedua adalah **tinggi** dan **lebar** dalam piksel.
- Dimensi terakhir adalah **tiga kanal warna** (merah, hijau, biru). Gabungan ketiganya menghasilkan warna pada gambar.
- Urutannya **color channels last** (`[H, W, C]`). Itu urutan bawaan PIL dan matplotlib. Sedangkan PyTorch, secara bawaan, memakai
  **color channels first** (`[C, H, W]`). Perdebatan urutan mana yang terbaik masih ada. Tidak apa-apa, karena dimensinya bisa kita atur ulang
  sesuai kode yang kita tulis.

Array itu sendiri berisi angka-angka (nilai piksel 0 sampai 255). Jika kamu mencoba gambar lain, polanya sama: array dengan nilai berbeda dan bentuk
`(tinggi, lebar, 3)`.

Memvisualisasikan gambar acak adalah satu cara menyatu dengan data. Hal yang sama berlaku pada domain lain: membaca beberapa contoh teks, atau mendengarkan
beberapa contoh audio, tergantung datamu.

Dari visualisasi tadi kita lihat bahwa ukuran tinggi dan lebar gambar **bervariasi**, tetapi semuanya punya tiga kanal warna karena berwarna.
Langkah berikutnya: menulis kode untuk mengubah **semua** gambar menjadi tensor PyTorch.

## Ringkasan

- `np.asarray(img)` mengubah gambar PIL menjadi array untuk matplotlib.
- Bentuk array: `[tinggi, lebar, kanal]` (color channels last). PyTorch memakai `[kanal, tinggi, lebar]`.
- Periksa bentuk data sejak awal agar tahu bentuk yang dibutuhkan model.
