# Rangkuman dan Latihan

## Learning objectives

- Merangkum alur dari notebook ke skrip Python.
- Mengenal tiga latihan bab ini.
- Mengetahui bahan bacaan tambahan.

Kita sudah membuat lima skrip yang memakai kode dari bab-bab sebelumnya untuk melatih model PyTorch dengan satu baris perintah. Kita mengambil notebook bagian 1 (cell mode) dan mengubahnya
menjadi bagian 2 (script mode).

## Rangkuman

- Alur kerja yang dipakai: bereksplorasi di notebook (misalnya Google Colab) untuk mencoba pilihan dan memastikan kode berjalan, lalu memindahkan kode yang berfungsi ke skrip Python.
- Kode PyTorch di dunia nyata sering berbentuk skrip, jadi penting akrab dengan PyTorch dalam bentuk skrip.
- Magic `%%writefile` mengubah isi sel menjadi file `.py`.
- Skrip harus mengimpor semua modul yang dibutuhkannya.
- Docstring gaya Google membantu orang lain dan dirimu sendiri memahami kode.
- Lima skrip: `data_setup.py`, `model_builder.py`, `engine.py`, `utils.py`, dan `train.py`.

## Latihan

1. **Ubah kode pengambilan data menjadi skrip.** Bagian "get data" (mengunduh dan mengekstrak data) belum kita jadikan skrip. Kodenya mirip dengan yang dipakai untuk membuat skrip lain.
2. **Gunakan modul `argparse`.** Ubah `train.py` agar menerima nilai hyperparameter lewat *argument flag* (misalnya `--batch_size`, `--lr`, `--num_epochs`) sehingga kita bisa
   melatih dengan hyperparameter berbeda dari command line. Ini cukup menantang. Bacalah dokumentasi `argparse` dan panduan seperti *Real Python: Command Line Interfaces in Python with argparse*.
3. **Buat skrip `predict.py`.** Skrip yang memprediksi sebuah gambar target dengan path berkas dan model tersimpan. Pada bab Custom Datasets kita sudah memprediksi gambar kustom;
   ubah kodenya menjadi skrip.

Tersedia template notebook latihan dan contoh solusi di repositori materi (folder `extras`). Kerjakan sendiri dulu, lalu bandingkan dengan solusi. Ada juga rekaman sesi langsung
yang menyelesaikan latihan di YouTube.

## Bahan tambahan

- Cara menyusun proyek Python (misalnya mengapa ada folder `going_modular` di dalam `going_modular`).
- Panduan gaya kode PyTorch (*PyTorch style guide*) yang menjadi inspirasi gaya kode di bab ini.
- Contoh skrip `train.py` untuk melatih model klasifikasi gambar kelas atas di repositori `torchvision`. Banyak hal di dalamnya yang belum kita bahas, tetapi membacanya memberi gambaran
  tentang apa yang bisa dituju untuk melatih model berkinerja tinggi.

Model kita saat ini masih kecil dan kinerjanya belum bagus. Cara meningkatkannya dibahas di bab berikutnya.

## Ringkasan

- Notebook untuk eksplorasi, skrip untuk kode yang dipakai ulang.
- Latihan: skrip pengambilan data, `argparse` untuk hyperparameter, dan skrip `predict.py`.
- Satu perintah, `python going_modular/train.py`, kini melatih dan menyimpan modelnya.
