# Contoh Penggunaan DL

## Learning objectives

- Mengenal contoh nyata penggunaan deep learning.
- Membedakan masalah *sequence to sequence*, klasifikasi, dan regresi.

![Contoh penggunaan deep learning](../assets/images/dl-use-cases.svg)

## Bisa untuk apa saja, asal bisa jadi angka

Machine learning (dan deep learning, yang merupakan bagian dari ML) bisa dipakai untuk hampir apa saja
selama sesuatu bisa **diubah menjadi angka** lalu diprogram untuk mencari pola di dalamnya.
Jika sesuatu bisa dikodekan menjadi angka, kemungkinan besar kita bisa membuat algoritma ML untuk
menemukan polanya.

Apakah pasti berhasil? Belum tentu. Karena itu machine learning dan deep learning sebagian seni,
sebagian sains: ilmuwan ingin tahu percobaannya akan berhasil, sedangkan seniman justru
tertarik dengan kemungkinan "mungkin berhasil, mungkin tidak". Dan jangan lupa aturan nomor 1:
jika tidak perlu, jangan dipakai.

## Contoh penggunaan

- **Recommendation** (rekomendasi). Halaman rekomendasi di platform video sudah sangat bagus,
  dan semuanya didukung deep learning.
- **Translation** (terjemahan). Dalam sepuluh tahun terakhir kualitas terjemahan makin baik.
  Seluruh Google Translate kini didukung deep learning.
- **Speech recognition** (pengenalan suara). Misalnya saat bertanya ke asisten suara.
- **Computer vision**. Contohnya *object detection*: menaruh kotak di sekitar area piksel
  yang paling mewakili objek yang dicari, misalnya mendeteksi mobil yang lewat di depan kamera.
- **Natural language processing (NLP)**. Memproses teks bahasa alami yang tidak terstruktur
  (email, cerita, dokumen) dan mencari pola di dalamnya, misalnya deteksi spam pada email.
  Ada yang didukung deep learning, ada yang tidak. Sekarang sulit membedakannya.

## Pengelompokan jenis masalah

| Jenis | Penjelasan | Contoh |
| --- | --- | --- |
| **Sequence to sequence** (seq2seq) | Satu urutan masuk, satu urutan keluar | Gelombang suara menjadi teks (speech recognition), terjemahan |
| **Regresi** | Memprediksi sebuah **angka** | Koordinat sudut kotak pada object detection: berapa piksel dari sumbu x dan sumbu y |
| **Klasifikasi** | Memprediksi apakah sesuatu itu satu hal atau hal lain (atau lebih dari dua kelas: *multiclass*) | Email ini spam atau bukan spam |

Pada object detection, regresi dipakai untuk menentukan posisi sudut-sudut kotak, lalu klasifikasi
dipakai untuk menentukan objek apa yang ada di dalam kotak itu.

## Ringkasan

- Apa pun yang bisa diubah menjadi angka berpotensi dipelajari polanya oleh ML.
- Contoh: rekomendasi, terjemahan, pengenalan suara, computer vision, dan NLP.
- Jenis masalah: sequence to sequence, regresi (memprediksi angka), klasifikasi (memilih kelas).
