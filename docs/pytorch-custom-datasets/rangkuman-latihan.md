# Rangkuman dan Latihan

## Learning objectives

- Merangkum alur bekerja dengan dataset kustom.
- Mengingat tiga hal yang harus sama saat memprediksi data kustom.
- Mengetahui latihan dan bahan tambahan untuk berlatih.

Kita sudah melewati banyak hal: memprediksi gambar kustom meski hasilnya berpiksel kasar dan secara kuantitatif belum bagus, tetapi secara kualitatif berhasil. Pelajaran utamanya adalah
sejumlah prapemrosesan agar gambar kustom berformat sama dengan yang diharapkan model.

## Tiga hal yang harus sama

Apa pun datanya (gambar, teks, audio), pastikan:

1. **Tipe data** benar. Pada kasus kita `torch.float32`.
2. **Device** sama dengan model. Gambar kustom dipindah ke GPU tempat model berada.
3. **Bentuk** benar. Kita menambah dimensi batch dan menyusun ulang jika perlu. Untuk gambar kita memakai urutan batch, kanal, tinggi, lebar. Bentuk yang tepat bergantung pada masalahmu,
   device bergantung pada perangkat yang kamu pakai, dan tipe data bergantung pada yang kamu pakai (`float32` atau lainnya).

Tiga kesalahan ini (tipe data, bentuk, device) akan menyertaimu terus.

## Poin utama bab ini

- PyTorch punya banyak fungsi bawaan untuk berbagai jenis data: visi, teks, audio, hingga sistem rekomendasi lewat pustaka domain (`torchvision`, `torchtext`, `torchaudio`, dan lainnya).
  `torchvision` menyediakan transformasi dan augmentasi gambar, dataset, dan utilitas. `torchdata` saat itu masih tahap beta (prototipe), cara lain untuk memuat data.
- Jika fungsi pemuat data bawaan tidak sesuai kebutuhan, tulis kelas dataset sendiri dengan subclass `torch.utils.data.Dataset`.
- Banyak pekerjaan machine learning adalah menyeimbangkan **overfitting** dan **underfitting**. Banyak riset dikhususkan untuk ini.
- Saat memprediksi data kustom, ingat tiga kesalahan besar: tipe data, bentuk, dan device yang salah.

## Latihan dan bahan tambahan

Bagian ini adalah waktumu berlatih. Ada **template notebook latihan** (dengan pertanyaan, kode kosong, dan komentar) serta **contoh solusi** di repositori materi. Anjuran:

1. Kerjakan template sendiri lebih dulu. Boleh membuka catatan bab ini, kode yang sudah ditulis, dan dokumentasi.
2. Jika buntu, lihat contoh solusi. Itu hanya salah satu cara, bukan yang paling benar; gunakan sebagai pembanding.
3. Tersedia juga rekaman sesi langsung penulisan solusi (lengkap dengan error dan percobaannya) di YouTube.

Bahan tambahan (*extra-curriculum*) juga tersedia di repositori; banyak hal yang disebut sepanjang bab ini ada di sana.

## Ringkasan

- Alur: siapkan data kustom (`ImageFolder` atau `Dataset` buatan sendiri), transformasi, DataLoader, model, training, evaluasi lewat kurva loss, lalu prediksi pada gambar kustom.
- Tiga hal yang harus selaras: tipe data, bentuk, dan device.
- Latihan adalah cara terbaik mengukuhkan materi: kerjakan sendiri dulu sebelum melihat solusi.
