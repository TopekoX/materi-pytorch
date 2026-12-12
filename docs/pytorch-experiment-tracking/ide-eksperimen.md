# Ide Eksperimen

## Learning objectives

- Mengenal hal-hal yang bisa diubah dalam eksperimen machine learning.
- Memahami kenapa eksperimen awal sebaiknya kecil dan cepat.

Jumlah eksperimen yang bisa dijalankan hampir tanpa batas, seperti jumlah model yang bisa dibangun. Tidak semua bisa dicoba, jadi apa yang perlu diuji? Apa pun yang bisa
dianggap sebagai **hyperparameter**:

- **Jumlah epoch** (waktu training).
- **Jumlah layer atau hidden unit.**
- **Jumlah data.** Saat ini kita memakai 10% data Food101 untuk pizza, steak, sushi. Menambah data atau mengumpulkan data baru sering menjadi hal terbaik yang bisa dilakukan: umumnya lebih banyak data berarti hasil lebih baik.
- **Learning rate.** Kita memakai Adam dengan 0,001; bisa dicoba nilai lain atau *learning rate scheduling* (learning rate yang berubah sepanjang waktu).
- **Optimizer**, misalnya SGD sebagai ganti Adam.
- **Augmentasi data**, terutama jika model overfitting.
- **Arsitektur model.** Selama ini kita hanya memakai EfficientNet, padahal `torchvision` punya banyak model pre-trained lain.

Tidak ada resep ajaib. Pertanyaan "apa yang membuat model terbaik" adalah inti riset machine learning. Jika terlihat banyak yang harus dilacak, itulah dunia machine learning.
Inilah salah satu alasan transfer learning sangat kuat: kita mulai dari model yang sudah bekerja lalu menyesuaikannya dengan masalah sendiri.

## Mulai kecil

Dataset pizza, steak, sushi 10% dibuat dengan sengaja kecil (cara pembuatannya ada di notebook ekstra repositori materi: mengunduh Food101 dari `torchvision`, lalu membuat pembagian sesuai persentase,
termasuk versi 20%). Alasannya: **eksperimen pertama harus berjalan cepat** sebelum diskalakan. Jika skala besar dilakukan di awal dan ternyata tidak berhasil, waktu terbuang.

Kita ingin eksperimen yang selesai dalam beberapa detik atau paling lama beberapa menit sebelum menggunakan seluruh dataset Food101.

## Ringkasan

- Apa pun yang berupa hyperparameter bisa dieksperimenkan: epoch, ukuran model, jumlah data, learning rate, optimizer, augmentasi, dan arsitektur.
- Mulai dari eksperimen kecil dan cepat agar cepat tahu apa yang tidak berhasil.
- Transfer learning memberi titik awal yang sudah bekerja.
