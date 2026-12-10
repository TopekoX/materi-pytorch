# Ringkasan Model dengan torchinfo

## Learning objectives

- Memasang dan memakai `torchinfo` untuk melihat ringkasan model.
- Membaca bentuk keluaran tiap layer dan jumlah parameter.
- Memahami hubungan jumlah parameter dengan ukuran model.

`torchinfo` adalah paket favorit untuk mengetahui informasi bentuk di dalam model PyTorch, secara terprogram. Sebelumnya kita memakai pernyataan `print` di `forward`.
Beri komentar pada baris `print(x.shape)` di metode `forward` agar tidak mencetak bentuk berlebihan saat training nanti, lalu jalankan ulang sel kelas dan pembuatan modelnya.

## Memasang dan memakai

Colab tidak menyertakan `torchinfo` secara bawaan (coba saja nanti, siapa tahu sudah ada). Maka kita coba impor, dan pasang jika belum:

```python
# Coba impor torchinfo; jika gagal, pasang dulu
try:
    import torchinfo
except:
    !pip install torchinfo
    import torchinfo

from torchinfo import summary
summary(model_0, input_size=[1, 3, 64, 64])  # contoh ukuran input
```

`input_size` adalah contoh ukuran data yang mengalir ke model. Di sini `[1, 3, 64, 64]` berarti satu batch berisi satu gambar. Boleh juga 32, atau ukuran gambar lain.
Di balik layar, `torchinfo` melakukan forward pass dengan model yang kamu beri dan ukuran input yang kamu tentukan. Jika ukurannya salah, muncul error, sama seperti saat kita
mencetak bentuk secara manual.

## Membaca hasilnya

Hasilnya tabel yang rapi. Kita melihat:

- Kelas `TinyVGG` tersusun dari tiga blok `Sequential`, dan di dalamnya kombinasi layer: konvolusi, ReLU, max pool, serta layer klasifikasi terakhir (`Flatten` dan `Linear`).
- Bentuk keluaran tiap layer, sehingga kamu bisa melihat bentuk berubah ketika data melewati model. Hasilnya sama dengan yang sudah kita periksa terhadap CNN Explainer.
- Jumlah **parameter** tiap layer. Parameter adalah nilai seperti bobot dan bias di tiap layer, yang awalnya acak. Tujuan deep learning adalah menyesuaikan angka-angka acak itu agar mewakili
  data. Di sini totalnya **8.083 parameter** (10 hidden unit, tiga kelas). Ini cukup kecil. Kamu akan menemui model dengan jutaan parameter, dan model terbaru bahkan memiliki miliaran.
- Perkiraan **ukuran model**. Ini membantu bila kamu punya batasan penyimpanan. Model ini kurang dari satu megabyte, sedangkan beberapa model bisa mencapai 500 MB bahkan lebih dari satu gigabyte.
  Makin besar model (lebih banyak layer dan parameter), makin banyak bobot dan bias yang bisa disesuaikan untuk mempelajari pola, tetapi ukuran total perkiraannya juga membesar.

`torchinfo` bisa dipakai pada hampir semua model PyTorch asal kamu memberi `input_size` yang benar. Kamu juga bisa memakainya untuk memverifikasi bentuk input dan output seperti sebelumnya.

Berikutnya kita menuju training model TinyVGG. Kita butuh fungsi training dan testing, mirip yang sudah dibuat di bab Computer Vision, tetapi untuk dataset kustom.

## Ringkasan

- `torchinfo.summary(model, input_size=...)` memberi tabel bentuk keluaran tiap layer, jumlah parameter, dan perkiraan ukuran model.
- Pasang dengan `pip` jika belum ada. Beri `input_size` yang sesuai dengan data model.
- Model TinyVGG kita punya 8.083 parameter dan ukurannya di bawah satu megabyte.
