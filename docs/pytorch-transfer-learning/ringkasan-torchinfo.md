# Ringkasan Model Pre-trained

## Learning objectives

- Memakai `torchinfo.summary` pada model pre-trained.
- Membaca kolom input, output, parameter, dan *trainable*.
- Memahami keuntungan feature extraction dari sisi parameter yang dilatih.

Sebelum menyiapkan model untuk feature extraction, kita lihat ringkasannya dengan `torchinfo`. Hasil `print(model)` hanya menampilkan struktur; `torchinfo` memberi detail lebih banyak.

```python
from torchinfo import summary

summary(model=model,
        input_size=(32, 3, 224, 224),   # contoh: batch 32, 3 kanal, tinggi dan lebar 224
        col_names=["input_size", "output_size", "num_params", "trainable"],
        col_width=20,
        row_settings=["var_names"])
```

- `input_size` adalah contoh ukuran data yang masuk ke model: batch, kanal warna, tinggi, lebar. Kita memakai 224 × 224 sesuai transformasi sebelumnya (ukurannya bisa lain jika transformasimu lain).
  (Ukuran batch bebas, misalnya 1 atau 32.)
- `col_names` menentukan kolom: ukuran input, ukuran output, jumlah parameter, dan apakah layer *trainable* (bisa dilatih).
- `col_width` dan `row_settings` hanya mengatur tampilan (`var_names` menampilkan nama variabel layer).

Dokumentasi `torchinfo` ada di GitHub (terima kasih kepada pembuatnya).

## Membaca ringkasan

- Gambar melewati banyak layer; tiap layer mengubah bentuk input dan output, dan punya jumlah parameter berbeda. Parameter itulah yang (diharapkan) mempelajari fitur berguna dari gambar.
- Pada bagian `features` (blok `Sequential`), gambar `[32, 3, 224, 224]` diproses menjadi tensor fitur. Lalu `AdaptiveAvgPool2d` memampatkannya: bentuk `[.., 1280, 7, 7]` menjadi `[.., 1280, 1, 1]`,
  lalu menjadi vektor fitur `[.., 1280]`.
- `classifier` mengubah vektor 1280 itu menjadi `[.., 1000]`, karena model dilatih pada ImageNet yang punya 1000 kelas. Untuk masalah kita (pizza, steak, sushi), angka ini harus menjadi **3**.
- Kolom *trainable* menunjukkan bahwa saat ini **semua layer dasar bisa dilatih**. Untuk feature extraction kita ingin membekukannya (`trainable = False`) dan hanya melatih output head.
- Total parameter model lebih dari 5 juta, jauh lebih banyak daripada TinyVGG, dan semuanya trainable. Makin banyak parameter yang dilatih, makin lama komputasinya. Model feature extraction
  umumnya cepat dilatih karena hanya sedikit parameter yang dilatih.
- Ringkasan juga memuat perkiraan **ukuran model** dalam megabyte. Ini perkiraan, jadi cek ukuran sebenarnya setelah model disimpan ke berkas. Ukuran penting saat deployment
  (tiga pertimbangan: kecepatan, ukuran, performa).

Berikutnya: membekukan layer dasar dan mengganti classifier.

## Ringkasan

- `summary(model, input_size=..., col_names=[...])` menampilkan bentuk, parameter, dan status trainable tiap layer.
- Model asli: classifier keluar 1000 kelas, semua parameter trainable.
- Targetnya: bekukan layer dasar dan ubah classifier menjadi 3 keluaran.
