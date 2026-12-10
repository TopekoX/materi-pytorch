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
