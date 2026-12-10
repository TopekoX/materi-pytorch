# Memperbaiki Model

## Learning objectives

- Mengenal cara memperbaiki model dari sisi model.
- Membedakan parameter dan hyperparameter.
- Memahami mengapa eksperimen sebaiknya mengubah satu hal per percobaan.

Hasil model kita belum memuaskan. Jaringan saraf seharusnya mampu mempelajari hampir apa saja, tetapi model kita belum bisa
memisahkan titik biru dari titik merah. Bagian ini membahas cara memperbaiki model.

## Cara memperbaiki dari sisi model

Opsi berikut berhubungan langsung dengan **model**, bukan dengan data:

| Opsi | Alasan |
| --- | --- |
| **Tambah layer** | Memberi model lebih banyak kesempatan mempelajari pola. Dua layer punya sekitar 20 angka, sepuluh layer punya jauh lebih banyak |
| **Tambah hidden unit** | Misalnya dari 5 menjadi 10 (`out_features`). Prinsipnya sama: lebih banyak parameter untuk mewakili data |
| **Latih lebih lama** (lebih banyak epoch) | Seratus kali melihat data mungkin belum cukup. Coba seribu |
| **Ganti fungsi aktivasi** | Kita memakai sigmoid di output, yang lazim untuk klasifikasi biner. Aktivasi juga bisa diletakkan di dalam model (ada petunjuk di sini, dibahas nanti) |
| **Ubah learning rate** | Terlalu kecil: model nyaris tidak belajar. Terlalu besar: pembaruan terlalu besar dan model "meledak" |
| **Ubah loss function** | Untuk sekarang, sigmoid dan binary cross entropy sudah standar |
| **Ganti optimizer** | Adam sering bekerja baik di banyak masalah, jadi bisa dicoba selain SGD |

Kata "berpotensi" penting: tidak semuanya pasti berhasil. Dataset kita sederhana, jadi jika terlalu banyak layer, model
mungkin mencoba mempelajari hal yang terlalu rumit.

Pada masalah learning rate yang terlalu besar, ada istilah *exploding gradient*: angkanya menjadi terlalu besar. Sebaliknya
ada *vanishing gradient*: gradiennya terlalu cepat mendekati nol.

Selain itu, ada juga cara memperbaiki dari sisi **data**. Umumnya, makin banyak sampel data, makin baik hasil model.
Di sini kita fokus pada sisi model.

## Hyperparameter

Semua opsi di atas adalah nilai yang bisa **kita**, sebagai machine learning engineer atau data scientist, ubah. Itulah
**hyperparameter**:

- **Parameter**: angka di dalam model (weights dan bias) yang diperbarui model sendiri.
- **Hyperparameter**: nilai yang kita tetapkan, misalnya jumlah layer, jumlah hidden unit, jumlah epoch, fungsi aktivasi,
  learning rate, dan loss function.

## Contoh model yang diperbesar

Bandingkan model awal dengan model yang diperbesar:

- Model awal: beberapa layer, `BCEWithLogitsLoss`, SGD, 10 epoch.
- Model besar: lebih banyak layer, hidden unit dari 100 menjadi 128 lalu 256 (kelipatan 8 populer di deep learning),
  ada `nn.ReLU` di antara layer linear, optimizer Adam, learning rate dibagi sepuluh, dan 100 epoch.

Ingat bahwa `out_features` suatu layer harus sama dengan `in_features` layer berikutnya.

Alur kerja PyTorch yang sudah dikenal: data, model, loss dan optimizer, training loop, evaluasi, lalu **memperbaiki lewat
eksperimen** (kita ada di langkah ini). TensorBoard (`torch.utils.tensorboard`) adalah alat untuk memantau eksperimen,
dibahas nanti. Model baru kita simpan setelah memuaskan.

Mulailah dari yang sederhana: tambah layer, tambah hidden unit, dan latih lebih lama, dengan pengaturan lain tetap sama.

## Ringkasan

- Perbaikan dari sisi model: tambah layer, tambah hidden unit, latih lebih lama, ganti aktivasi, ubah learning rate,
  ganti loss atau optimizer.
- Parameter dipelajari model, hyperparameter ditentukan oleh kita.
- `out_features` suatu layer harus cocok dengan `in_features` layer berikutnya.
