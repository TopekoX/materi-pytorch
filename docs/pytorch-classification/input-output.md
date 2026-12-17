# Input dan Output

## Learning objectives

- Memahami bentuk input dan output pada masalah klasifikasi.
- Memahami bahwa output model adalah probabilitas prediksi.
- Mengenal bentuk tensor gambar: batch size, color channels, tinggi, dan lebar.

Bayangkan aplikasi yang memahami makanan pada foto yang kita ambil, misalnya bernama *Food Vision*. Alurnya:
input, algoritma machine learning, lalu output.

![Alur klasifikasi gambar: foto diubah menjadi tensor angka, diproses neural network, menghasilkan probabilitas per kelas, lalu menjadi label](../assets/images/classification-input-output.svg)

## Input: representasi numerik

Komputer dan algoritma machine learning menyukai angka. Foto harus diwakili secara numerik. Misalkan setiap foto
otomatis diubah ukurannya menjadi persegi 224 x 224 piksel (ukuran yang cukup umum di computer vision). Gambar lalu
diwakili oleh tiga dimensi:

- **lebar** (*width*),
- **tinggi** (*height*),
- **color channels** (merah, hijau, biru). Setiap piksel punya nilai merah, hijau, dan biru yang menentukan warnanya.

Nilai-nilai piksel inilah yang dimasukkan ke algoritma. Algoritma tersebut sering sudah ada, dan jika belum, kita
punya bekal untuk membangunnya dengan PyTorch.

## Output: probabilitas prediksi

Output model tidak pernah benar-benar pasti ("ini pasti pizza"). Ia memberi **probabilitas prediksi** (*prediction
probabilities*) untuk setiap kelas, bernilai antara 0 dan 1. Makin dekat ke 1, makin yakin model.

Contoh untuk satu foto, dengan tiga kelas (sushi, steak, pizza): nilai tinggi untuk sushi, rendah untuk steak, dan rendah
untuk pizza. Jika model salah pada sebuah foto, kita bisa menambah data, memperbaiki algoritma, dan melatih ulang
untuk memperbaiki prediksi. Itulah gagasan machine learning.

Angka-angka probabilitas ini lalu diubah lagi menjadi label yang dimengerti manusia (kata *sushi*, *steak*, atau
*pizza*) lewat kode.

## Bentuk tensor

Untuk contoh klasifikasi gambar, bentuk tensor input kira-kira:

```text
[batch_size, color_channels, height, width]   # misalnya [32, 3, 224, 224]
```

- **`batch_size`**: berapa gambar yang dilihat model sekaligus. Dalam kode ini nanti diisi otomatis oleh PyTorch
  (sering dituliskan `None`). Nilai umum adalah 32. Alasannya, komputer tidak punya daya komputasi tak terbatas,
  sehingga melihat gambar per kelompok kecil (*mini-batch*) lebih efisien. Kelipatan 8 juga cenderung efisien.
- **`color_channels`**: 3 (RGB).
- **`height`** dan **`width`**: misalnya 224 dan 224.

Urutan dimensinya masih diperdebatkan di bidang ini. Bisa tinggi, lebar, lalu color channels, atau color channels lebih
dulu. Bawaan PyTorch saat ini adalah **color channels dulu** (`[C, H, W]`), meskipun urutannya bisa diubah karena
tensor fleksibel.

Bentuk output untuk klasifikasi tiga kelas adalah `[3]` per sampel, yaitu satu probabilitas untuk setiap kelas.

!!! note "Bentuk bergantung pada masalah"
    Jika hanya perlu menebak kucing atau anjing, representasi gambar inputnya tetap sama, tetapi output-nya
    menjadi dua kelas. Pada klasifikasi biner, outputnya bahkan bisa berbentuk satu nilai saja. Semua ini akan
    dilihat langsung di kode.

Yang tidak berubah: **input dikodekan sebagai representasi numerik, dan output biasanya berupa probabilitas prediksi
untuk setiap kelas.**

## Ringkasan

- Input klasifikasi harus berupa angka (tensor). Gambar diwakili oleh batch size, color channels, tinggi, dan lebar.
- Output berupa probabilitas prediksi per kelas, yang kemudian diubah menjadi label.
- `batch_size` umumnya 32. Bentuk input dan output bergantung pada masalah yang dikerjakan.
