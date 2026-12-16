# Apa itu Klasifikasi

## Learning objectives

- Memahami arti masalah klasifikasi.
- Membedakan klasifikasi biner, multiclass, dan multi-label.
- Mengetahui garis besar isi bab ini.

Bab sebelumnya membahas **regresi**, yaitu memprediksi sebuah angka. Bab ini membahas **klasifikasi**, yaitu memprediksi
sebuah hal: apakah sesuatu itu A atau B. Regresi dan klasifikasi adalah dua masalah terbesar di machine learning:
memprediksi angka atau memprediksi sesuatu.

!!! tip "Kalau menemui kesulitan"
    Caranya sama seperti bab sebelumnya: ketik dan jalankan kodenya sendiri, baca *docstring*
    (`Shift + Cmd + Space` di Mac atau `Shift + Ctrl + Space` di Windows), cari pesan error di internet, lalu bertanya
    di tab *Discussions* repositori materi dengan menyertakan kode dan pertanyaanmu.

## Contoh masalah klasifikasi

Kamu mungkin sudah bertemu klasifikasi berbasis machine learning setiap hari.

| Jenis | Pertanyaan contoh | Keterangan |
| --- | --- | --- |
| **Biner** (*binary*) | Apakah email ini spam atau bukan? | Satu hal atau yang lain. Cukup dua pilihan |
| **Multiclass** | Apakah foto ini sushi, steak, atau pizza? | Lebih dari dua kelas. Setiap sampel mendapat **satu** label |
| **Multi-label** | Tag apa yang cocok untuk artikel ini? | Satu sampel bisa punya **lebih dari satu** label |

- **Biner**: jika masalahnya bisa dibagi menjadi satu hal atau hal lain, itu klasifikasi biner. Misalnya spam atau bukan
  spam (1 atau 0), atau foto anjing atau kucing.
- **Multiclass**: jumlah kelasnya bisa tiga, sepuluh, atau seribu. Dataset ImageNet yang populer untuk computer vision
  punya seribu kelas objek, jadi itu multiclass.
- **Multi-label**: contohnya artikel Wikipedia tentang deep learning yang memiliki beberapa kategori sekaligus
  (deep learning, jaringan saraf tiruan, kecerdasan buatan, dan seterusnya). Model bisa diminta menebak semua kategori
  yang relevan untuk satu artikel.

Perbedaan multiclass dan multi-label mudah tertukar. Multiclass punya banyak kelas tetapi **satu label per sampel**,
sedangkan multi-label bisa memberi **beberapa label** pada satu sampel.

### Multiclass vs multi-label

**Multiclass: pilih satu.** Kamu membuat aplikasi penebak makanan dengan tiga kelas: pizza, steak, dan sushi. Satu foto
hanya boleh mendapat satu jawaban.

| Foto | pizza | steak | sushi | Jawaban |
| --- | --- | --- | --- | --- |
| Foto 1 | **1** | 0 | 0 | pizza |
| Foto 2 | 0 | 0 | **1** | sushi |
| Foto 3 | 0 | **1** | 0 | steak |

Di setiap baris **selalu ada tepat satu angka 1**. Angka 1 berarti "ya", angka 0 berarti "tidak".

**Multi-label: centang semua yang cocok.** Kamu membuat aplikasi galeri foto yang memberi tag otomatis, dengan pilihan
tag: pantai, orang, dan anjing. Satu foto boleh mendapat beberapa tag sekaligus.

| Foto | pantai | orang | anjing | Jawaban |
| --- | --- | --- | --- | --- |
| Anak bermain dengan anjing di pantai | **1** | **1** | **1** | pantai, orang, anjing |
| Orang berjalan di pantai | **1** | **1** | 0 | pantai, orang |
| Anjing tidur di sofa | 0 | 0 | **1** | anjing |
| Semangkuk sup di meja | 0 | 0 | 0 | tidak ada tag |

Di setiap baris angka 1 bisa berjumlah **nol, satu, atau lebih**.

Cara cepat membedakannya, tanyakan: "Bisakah satu sampel punya dua jawaban yang benar sekaligus?"

- **Tidak**, berarti multiclass. Contoh lain: mengenali satu angka tulisan tangan (0 sampai 9). Satu gambar angka tidak
  mungkin bernilai 3 sekaligus 8.
- **Ya**, berarti multi-label. Contoh lain: menentukan genre film. Satu film bisa bergenre aksi sekaligus komedi.

Perhatikan bahwa jumlah pilihannya sama-sama tiga pada kedua tabel di atas. Yang membedakan bukan banyaknya kelas,
melainkan **berapa label yang boleh dimiliki satu sampel**.

Contoh biner lain: model dilatih dengan 10.000 foto anjing dan 10.000 foto kucing, lalu diberi foto acak dan ditanya
anjing atau kucing. Jika kemudian foto ayam ditambahkan, masalahnya menjadi multiclass karena ada lebih dari dua pilihan.

## Yang dibahas di bab ini

- Arsitektur model klasifikasi dengan neural network.
- Bentuk input dan output (fitur dan label). Neural network menyukai input numerik, yang biasanya berupa tensor.
- Membuat data sendiri untuk dilihat, dilatih, dan dipakai memprediksi.
- Membuat model untuk klasifikasi, yang sedikit berbeda dari model regresi tetapi tidak jauh berbeda.
- Loss function dan optimizer untuk klasifikasi.
- Training loop dan testing loop, serta menyimpan dan memuat model.
- **Non-linearitas**: jika garis lurus adalah linear, bayangkan seperti apa garis yang tidak lurus. Ini akan menjadi
  senjata penting untuk masalah klasifikasi.
- Metrik untuk mengevaluasi model klasifikasi.

Seperti sebelumnya, pendekatannya adalah memasak kode bersama-sama. Sebelum mulai, sub-bab berikutnya membahas
bentuk input dan output pada klasifikasi.

## Ringkasan

- Klasifikasi memprediksi sebuah hal. Regresi memprediksi sebuah angka.
- Jenisnya: biner (dua pilihan), multiclass (lebih dari dua kelas, satu label per sampel), dan multi-label (satu sampel
  bisa punya beberapa label).
