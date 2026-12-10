# Rangkuman dan Latihan

## Learning objectives

- Meninjau seluruh alur kerja computer vision yang sudah dikerjakan.
- Mengetahui latihan dan bacaan tambahan untuk bab ini.

## Yang sudah kita kerjakan

Kita menulis banyak kode PyTorch untuk computer vision:

1. Mengenal pustaka computer vision di PyTorch, terutama `torchvision`.
2. Mengambil dataset **FashionMNIST**. Masih banyak dataset lain di `torchvision.datasets`; coba terapkan langkah yang sama pada dataset lain.
3. Menyiapkan **DataLoader**: mengubah data menjadi batch.
4. Membangun **model baseline**. Langkah penting karena baseline biasanya sederhana dan menjadi pembanding yang ingin diperbaiki lewat eksperimen.
5. Membuat prediksi dan mengevaluasi model 0, serta mengukur waktunya. Kita belajar bahwa GPU tidak selalu mempercepat kode, terutama pada dataset kecil,
   karena ada overhead penyalinan data dari CPU ke GPU.
6. Mencoba model dengan non-linearitas, yang ternyata tidak memperbaiki baseline.
7. Membangun **convolutional neural network** dengan mereplikasi CNN Explainer lewat kode PyTorch murni. Bagian ini paling banyak memakan waktu,
   jadi ulangi berkali-kali dan rujuk situs CNN Explainer untuk memahami apa yang terjadi di balik layar.
8. Membandingkan hasil antar eksperimen: CNN terbaik, walau waktu trainingnya lebih lama (dan waktunya bergantung pada perangkat keras).
9. Membuat dan mengevaluasi **prediksi acak** dengan model terbaik. Memvisualisasikan prediksi membantu memahami apa yang "dipikirkan" model.
10. Membuat **confusion matrix** dengan dua pustaka: `torchmetrics` dan `mlxtend`.
11. **Menyimpan dan memuat** model terbaik, lalu memastikan hasilnya sama.

Kamu sudah menyelesaikan satu masalah computer vision dari awal sampai akhir.

## Latihan

Latihan di bab ini berfokus pada pengulangan kode dari bab ini. Beberapa soal berupa kode, sebagian berupa teks, dan semuanya bisa dikerjakan dengan
merujuk ke materi di atas. Contoh soal pertama: sebutkan tiga bidang industri tempat computer vision digunakan saat ini.

Saran: kerjakan sendiri dulu. Jika buntu, lihat dokumentasi PyTorch, baru terakhir cek contoh solusi.

## Bacaan tambahan

- Untuk memahami CNN secara mendalam (karena kita banyak berfokus pada kode): materi pengantar *Deep Computer Vision* dari MIT.
- Luangkan sekitar 10 menit menjelajahi pustaka `torchvision`, terutama model CNN yang paling umum di `torchvision.models`.
- Untuk lebih banyak model computer vision *pre-trained* di PyTorch, lihat pustaka **`timm`** (PyTorch Image Models), yang kamu mungkin
  temui jika mendalami computer vision.

## Ringkasan

- Alur lengkap: dataset, DataLoader, baseline, eksperimen (non-linearitas, CNN), perbandingan, prediksi, confusion matrix, simpan dan muat model.
- Mulai dari baseline yang sederhana, lalu perbaiki lewat eksperimen.
- Visualisasikan prediksi, jangan hanya mengandalkan angka.
