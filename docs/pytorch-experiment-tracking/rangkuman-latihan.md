# Rangkuman dan Latihan

## Learning objectives

- Merangkum poin utama bab ini.
- Mengenal latihan dan bahan tambahan.

Kita sudah menutup lingkaran alur kerja PyTorch yang dimulai sejak bab PyTorch Workflow:

1. Menyiapkan data dan mengubahnya menjadi tensor.
2. Memilih atau membangun model pre-trained yang sesuai masalah.
3. Membuat loss function dan optimizer.
4. Membuat loop training (sudah dimasukkan ke `engine.py`).
5. Melatih model dan membuat prediksi.
6. Mengevaluasi model secara kuantitatif dan kualitatif.
7. Memperbaiki lewat eksperimen, lalu menyimpan dan memuat model terlatih untuk prediksi pada data kustom.

Tujuan bab ini adalah membuat pelacakan eksperimen yang terprogram.

## Poin utama

- **Experiment, experiment, experiment.** Lakukan banyak percobaan.
- **Jaga eksperimen tetap kecil** agar bisa bekerja cepat. Eksperimen awal sebaiknya hanya beberapa detik sampai beberapa menit. Semakin banyak eksperimen, semakin cepat kita tahu apa yang tidak berhasil,
  dan itulah inti sains.
- **Setelah ketemu yang berhasil, skala naik.** Misalnya, karena EfficientNet_B2 terbaik, cobalah pada seluruh kelas Food101 (sebaiknya mulai dari 10% gambar pada 101 kelas, bukan langsung seluruhnya).
- **Pelacakan terprogram** butuh beberapa langkah persiapan (membuat writer, TensorBoard, dan seterusnya), tetapi dalam jangka panjang sepadan, karena banyak eksperimen bisa diperiksa sekaligus secara visual.
- Pelacak eksperimen lain: TensorBoard (terintegrasi dengan PyTorch), Weights & Biases, dan MLflow (library open source untuk siklus hidup MLOps).

## Latihan

Di repositori materi ada template notebook latihan nomor tujuh dan notebook contoh solusi. Latihan yang disarankan:

1. **Coba model yang lebih besar**, misalnya EfficientNet_B3 atau yang lain.
2. **Coba augmentasi data** pada data latih.
3. **Skala naik**, misalnya ke data Food101 yang lebih besar.

Kerjakan sendiri dulu, lalu bandingkan dengan solusi.

## Ringkasan

- Experiment tracking terprogram memakai `SummaryWriter`, satu folder log per eksperimen, dan TensorBoard.
- Delapan eksperimen (model, data, epoch) menunjukkan tren: model lebih besar, data lebih banyak, dan training lebih lama cenderung lebih baik.
- Simpan setiap model terlatih agar model terbaik bisa dimuat dan dipakai kembali.
