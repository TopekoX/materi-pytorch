# Hasil Baseline

## Learning objectives

- Menjalankan training model baseline dan membaca hasilnya.
- Menilai apakah hasil di lingkunganmu masih "sewajarnya".
- Menyadari bahwa baseline ini menjadi pembanding untuk model berikutnya.

## Menjalankan training

Saat sel pada sub-bab sebelumnya dijalankan, kemungkinan muncul error indentasi (`IndentationError`) karena satu baris
bergeser satu spasi. Ini sangat umum: kode yang tampak benar bisa gagal hanya karena posisinya meleset satu spasi. Rapikan
indentasi baris demi baris agar sejajar dengan yang seharusnya.

Setelah diperbaiki, progress bar `tqdm` muncul dan menampilkan epoch yang sedang berjalan. Pesan `Looked at ...` menunjukkan
berapa sampel yang sudah dilihat dari 60.000. Training tiga epoch berjalan cepat karena datasetnya kecil.

Hasil yang diamati pada percobaan di sini:

- **Akurasi uji sekitar 83%**: untuk 100 gambar, model menebak benar sekitar 83. Itu baseline yang cukup bagus untuk model
  linear **tanpa** non-linearitas.
- Loss latih dan loss uji sama-sama menurun (di kisaran sekitar 0,45 sampai 0,48).
- Waktu training sekitar 20 detik di CPU.

!!! note "Angkamu bisa berbeda"
    Angka bisa sedikit berbeda dari di atas karena sifat acak machine learning, walau seed sudah diatur. Yang penting masih berada
    di "kisaran yang sama". Jika akurasimu 25% (bukan 83%), kemungkinan ada yang salah. Jika 83,6%, itu wajar. Untuk
    waktu training, hasilnya sangat bergantung pada perangkat keras yang dipakai. Jika waktunya sepuluh kali lebih lama,
    kemungkinan ada masalah; jika sepuluh kali lebih cepat, bagus.

Hasil ini menjadi **baseline** yang akan kita coba perbaiki: akurasi sekitar 83% dan waktu training sekitar 20 detik. Nanti kita
lihat apa yang bisa dilakukan dengan model di GPU, lalu dengan convolutional neural network.

## Ringkasan

- Error indentasi sering terjadi dan solusinya merapikan spasi.
- Baseline linear (tanpa non-linearitas) mencapai akurasi uji sekitar 83% dengan training sekitar 20 detik di CPU.
- Angka persis bergantung pada perangkat keras dan keacakan. Perhatikan "kisarannya".
