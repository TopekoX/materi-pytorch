# Intuisi Training

## Learning objectives

- Memahami tujuan training: dari parameter acak ke parameter yang lebih baik.
- Memahami apa itu *loss function* dan istilah lain untuknya.
- Mengenal tiga hal yang diperlukan untuk training: loss function, optimizer, dan training loop.

Model kita belum bagus. Di sub-bab ini disiapkan intuisi sebelum menulis kode training.

## Tujuan training

Tujuan training adalah membuat model berpindah dari parameter yang belum diketahui (bisa acak) ke parameter yang
lebih baik. Dengan kata lain, dari representasi data yang buruk ke yang lebih baik.

Pada plot kita, titik merah adalah representasi model dan titik hijau adalah data yang ingin direpresentasikan.
Saat ini kecocokannya buruk.

!!! note "Parameter awal tidak harus acak"
    Parameter awal bisa nol, atau diambil dari model lain. Cara terakhir disebut *transfer learning*, yang dibahas
    di bab selanjutnya.

## Loss function

Kita butuh cara mengukur seberapa buruk prediksi model. Caranya dengan **loss function**.

> Loss function mengukur seberapa salah prediksi model dibanding keluaran ideal. **Makin kecil makin baik.**

Cara paling sederhana: ukur jarak antara setiap titik merah dan titik hijau pasangannya, lalu ambil rata-ratanya.

Istilah lain untuk loss function adalah **cost function** dan **criterion**. Perbedaan formalnya mungkin ada
di bidang yang berbeda, tetapi di sini kita memakai "loss function".

## Tiga hal yang diperlukan untuk training

| Komponen | Fungsi |
| --- | --- |
| **Loss function** | Mengukur seberapa salah prediksi model. Lebih kecil lebih baik |
| **Optimizer** | Mempertimbangkan loss lalu menyesuaikan parameter model (misalnya `weight` dan `bias`) untuk memperbaiki loss |
| **Training loop** (dan testing loop) | Kode khusus PyTorch yang menjalankan proses belajar dan evaluasi |

Parameter model dapat dilihat dengan `model_0.state_dict()`. Di model kita ada dua, tetapi prinsipnya sama untuk
model dengan jutaan parameter: ambil loss function, kecilkan nilainya, dan optimizer menggeser parameter ke arah
yang memperbaiki loss.

Model ideal memprediksi tepat seperti data uji, sehingga loss-nya nol.

Sub-bab berikutnya membahas loss function dan optimizer untuk masalah ini. Setelah itu baru training loop
dan testing loop.

## Ringkasan

- Training memindahkan model dari parameter acak ke parameter yang lebih baik.
- Loss function mengukur seberapa salah prediksi. Disebut juga cost function atau criterion.
- Optimizer menyesuaikan parameter agar loss mengecil.
- Selain keduanya, diperlukan training loop dan testing loop.
