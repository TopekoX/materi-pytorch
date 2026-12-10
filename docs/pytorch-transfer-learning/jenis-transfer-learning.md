# Jenis Transfer Learning

## Learning objectives

- Membedakan model asli, feature extraction, dan fine-tuning.
- Memahami arti *frozen layer*.
- Mengetahui kapan memakai tiap jenis.

Ada beberapa istilah di sekitar transfer learning (backbone, feature extractor, foundation model), tetapi semuanya merujuk pada hal serupa. Model yang kita fokuskan adalah **feature extractor**
berbasis EfficientNet_B0.

![Model asli, feature extraction, dan fine-tuning](../assets/images/transfer-learning-kinds.svg)

## Tiga bentuk

**1. Model asli (tanpa perubahan).** Model dipakai apa adanya. Cocok jika datamu persis seperti data yang dipakai melatih model itu.

**2. Feature extraction.** Kita:

- mempertahankan semua layer dasar (*base layers*, atau *backbone*) dalam keadaan **frozen** (dibekukan). Artinya parameternya tidak diperbarui selama training, karena sudah dipelajari
  pada ImageNet;
- mengganti data input dengan data kustom kita (tiga kelas makanan);
- mengubah **output head** (layer keluaran) sehingga sesuai jumlah kelas kita: 3 untuk pizza, steak, sushi (10 jika ada 10 kelas, 100 jika 100 kelas).

Satu-satunya bagian yang bisa dilatih adalah output head yang baru. Pada EfficientNet_B0, bagian `features` mengubah gambar menjadi tensor fitur, `avgpool` memampatkannya menjadi vektor berukuran
1280, dan `classifier` mengubahnya menjadi keluaran kelas (1000 pada ImageNet, kita ganti menjadi 3).

Fitur dipelajari sendiri oleh model; kita tidak mendefinisikan apa itu fitur. Fitur bisa saja berupa pizza yang agak melengkung, steak yang lebih gelap, atau sushi yang sering berupa banyak
potongan kecil di piring.

**3. Fine-tuning.** Kita membuka (*unfreeze*) sebagian layer dasar dan memperbarui bobotnya agar cocok dengan data kustom. Cara ini paling cocok jika punya **banyak data latih**. Di kasus kita
datanya hanya sekitar 100-an gambar per kelas, jadi feature extraction lebih tepat. Jika kamu punya seribu gambar per kelas, fine-tuning layak dicoba.

Urutan yang lazim: mulai dari model asli (foundation model), lakukan feature extraction (latih output layer untuk data kustom), lalu pelan-pelan lakukan fine-tuning dengan membuka layer dari
atas ke bawah.

## Tabel ringkas

| Jenis | Kapan dipakai |
| --- | --- |
| Model asli tanpa perubahan | Data persis seperti yang dipakai melatih model asli |
| Feature extraction | Data kustom sedikit |
| Fine-tuning | Data kustom banyak |

Fine-tuning adalah bahan belajar tambahan setelah bab ini. Kita fokus pada feature extraction, yang pertama-tama membutuhkan persiapan model asli.

## Ringkasan

- Frozen layer = parameter tidak diperbarui selama training.
- Feature extraction: bekukan layer dasar, ganti output head sesuai jumlah kelas.
- Fine-tuning: buka sebagian layer dasar; cocok untuk data besar.
