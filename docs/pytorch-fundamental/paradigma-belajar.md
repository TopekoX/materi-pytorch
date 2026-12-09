# Paradigma Belajar

## Learning objectives

- Membedakan supervised, unsupervised, self-supervised, dan transfer learning.
- Mengetahui paradigma mana yang akan dipraktikkan dengan kode PyTorch.
- Mengenal reinforcement learning secara singkat.

![Jenis-jenis paradigma belajar](../assets/images/learning-paradigms.svg)

## Supervised learning

Pada supervised learning kita punya **data dan label**. Contohnya resep ayam panggang nenek dari
Sisilia: ada banyak data masukan (bahan mentah seperti sayuran dan ayam) dan banyak contoh
seperti apa hasil yang seharusnya.

Contoh lain: membedakan foto kucing dan anjing. Kita punya seribu foto kucing dan seribu foto anjing,
dan kita tahu mana yang kucing dan mana yang anjing. Foto-foto itu diberikan ke algoritma machine learning.
Jadi ada **data** (foto) dan **label** (kucing atau anjing) untuk setiap foto.

## Unsupervised dan self-supervised learning

Di sini kita hanya punya **data itu sendiri**, tanpa label. Pada contoh kucing dan anjing, kita hanya
punya foto-fotonya, tanpa label "kucing" atau "anjing".

Dengan self-supervised learning, algoritma bisa belajar representasi bawaan dari data. Representasi
di sini berarti pola di dalam angka, atau *weights*, atau *features*: banyak nama untuk hal yang sama.
Algoritma bisa menemukan pola dasar pada gambar anjing dan kucing, tapi belum tentu tahu mana yang
anjing dan mana yang kucing. Setelah itu kita bisa meminta, "tunjukkan pola yang kamu pelajari", lalu
kita sendiri yang menandai: pola seperti ini anjing, pola seperti itu kucing.

Jadi unsupervised dan self-supervised learning belajar **hanya dari data itu sendiri**.

## Transfer learning

Transfer learning adalah paradigma yang sangat penting dalam deep learning. Caranya: mengambil
pola yang sudah dipelajari satu model dari sebuah dataset, lalu memindahkannya ke model lain.

Misalnya kita ingin membuat model supervised learning untuk membedakan foto kucing dan anjing.
Kita bisa mulai dari model yang sudah mempelajari pola pada gambar, lalu memindahkan pola dasar
itu ke model kita, sehingga model kita punya **awal yang lebih baik**. Ini teknik yang sangat kuat.

## Yang akan dipraktikkan

Di materi ini kita menulis kode untuk dua paradigma: **supervised learning** dan **transfer learning**,
dua paradigma yang paling umum dalam machine learning dan deep learning. Meski begitu, gaya
kodenya bisa diadaptasi ke paradigma belajar lain.

## Reinforcement learning

Ada satu paradigma yang tidak masuk bagan di atas, karena berada di "kelompok"-nya sendiri:
**reinforcement learning**. Ini hanya perkenalan singkat, silakan dipelajari lebih lanjut sendiri.

![Reinforcement learning](../assets/images/reinforcement-learning.svg)

Idenya: ada sebuah **environment** (lingkungan) dan sebuah **agent** yang melakukan **aksi** di dalamnya.
Agent menerima kembali **reward** dan **observasi**.

Contoh: kamu ingin mengajari anjing buang air di luar rumah. Kamu memberi hadiah saat anjing
buang air di luar, dan tidak memberi hadiah saat anjing buang air di sofa.

## Latihan

Cari tahu sendiri: deep learning dipakai untuk apa saja saat ini? Kumpulkan beberapa idemu sendiri.

## Ringkasan

- Supervised learning: data + label.
- Unsupervised dan self-supervised learning: hanya data, tanpa label.
- Transfer learning: memindahkan pola yang sudah dipelajari satu model ke model lain.
- Reinforcement learning: agent melakukan aksi di environment dan menerima reward serta observasi.
- Yang dipraktikkan dengan kode PyTorch: supervised learning dan transfer learning.
