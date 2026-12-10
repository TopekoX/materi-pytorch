# Apa itu Transfer Learning

## Learning objectives

- Memahami arti transfer learning dan istilah model pre-trained.
- Mengetahui alasan memakai transfer learning.
- Mengaitkannya dengan cara memperbaiki model yang sudah dipelajari.

Transfer learning adalah salah satu topik paling menarik di machine learning.

## Mendapatkan bantuan

Sama seperti bab lain: ikuti kodenya dan jalankan sendiri, baca docstring dengan `Shift + Cmd/Ctrl + Space` (atau lewat dokumentasi PyTorch jika sulit dibaca di Colab), dan jika masih buntu,
tanyakan di halaman diskusi GitHub repositori materi. Semua materi dan versi buku dari bab ini ada di repositori.

## Apa itu transfer learning?

Kita sudah membangun beberapa model, tetapi tentu sudah ada orang yang meluangkan waktu merancang model yang tepat untuk suatu pekerjaan. Itulah inti transfer learning:
**mengambil pola yang sudah dipelajari satu model pada satu dataset, lalu menyesuaikannya untuk masalah kita sendiri.**

Contoh pada visi komputer: ada dataset besar bernama ImageNet (versi tradisional memiliki lebih dari satu juta gambar dalam seribu kelas; versi besarnya sekitar 14 juta gambar).
Banyak orang telah melatih model visi komputer pada ImageNet. Kita bisa memakai pola dari jaringan saraf yang dilatih pada jutaan gambar itu, lalu menyesuaikannya untuk masalah
kita: *Food Vision Mini*, yaitu klasifikasi foto makanan.

Contoh pada pemrosesan bahasa alami (NLP): sebuah jaringan dilatih pada seluruh Wikipedia untuk membuat model bahasa. Model itu belajar struktur bahasa, misalnya kata apa yang cocok pada posisi
tertentu dalam kalimat. Kita bisa menyesuaikannya menjadi mesin deteksi spam: apakah sebuah email spam atau bukan?

Inti pelajarannya: kita mengambil apa yang sudah dipelajari satu model pada satu dataset, biasanya dataset besar. Proses melatih model awal itu disebut **pre-training**, dan modelnya disebut
**model pre-trained**. Model itu mempelajari pola (bobot atau parameter) dari ruang masalah yang mirip dengan masalah kita, lalu kita menyetel pola-pola tersebut untuk masalah spesifik.

Istilah lain: belakangan banyak orang menyebut model pre-trained sebagai **foundation model**. Keduanya bisa dipertukarkan. (Machine learning punya banyak istilah untuk hal yang sama.)

## Mengapa memakai transfer learning?

1. **Memakai arsitektur yang sudah terbukti.** Saat membangun TinyVGG, kita merancang arsitektur layer demi layer. Dengan transfer learning, kita bisa memakai arsitektur yang sudah
   dirancang peneliti dan terbukti bekerja pada masalah yang mirip.
2. **Memakai pola yang sudah dipelajari** pada data yang mirip dengan datamu. Hasilnya sering bagus meski **datanya sedikit**.

Secara visual: model pre-trained seperti EfficientNet (arsitektur visi komputer) sudah bekerja baik pada tugas visi. Kita ekstrak pola yang sudah dipelajari, lalu menyetelnya untuk Food Vision
Mini. Idealnya, model yang disetel itu berkinerja lebih baik daripada model yang dilatih dari nol (seperti TinyVGG kita).

Sebuah makalah riset tentang melatih Vision Transformer (ViT) menyatakan bahwa sebagian besar praktisi jarang melakukan pre-training pada dataset terbesar, melainkan memakai set parameter yang tersedia
untuk umum. Makalah itu juga menyimpulkan bahwa di berbagai dataset, bahkan ketika data yang diminati hanya berhubungan lemah dengan data pre-training, transfer learning tetap menjadi pilihan terbaik
yang tersedia. Jeremy Howard (pendiri fast.ai) juga menekankan bahwa transfer learning adalah hal yang benar-benar membuat perbedaan: lebih banyak orang bisa menghasilkan karya kelas dunia dengan
sumber daya dan data yang lebih sedikit.

## Kaitan dengan memperbaiki model

Pada bab sebelumnya kita mempelajari cara mengurangi overfitting: menambah data, augmentasi, data yang lebih baik, atau **transfer learning**. Dengan transfer learning, kita mengambil pola yang sudah
dipelajari pada satu masalah dan menyesuaikannya dengan masalah kita.

## Ringkasan

- Transfer learning = mengambil parameter yang dipelajari model pada dataset lain, lalu menyesuaikannya dengan masalah kita.
- Model hasil pre-training disebut model pre-trained atau foundation model.
- Alasannya: memakai arsitektur yang sudah terbukti dan pola yang sudah dipelajari, sehingga hasil bagus dengan data lebih sedikit.
