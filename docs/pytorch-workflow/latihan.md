# Latihan

## Learning objectives

- Mengulang seluruh alur kerja PyTorch lewat latihan berbasis kode.
- Mengetahui bacaan tambahan untuk memperdalam materi bab ini.

Kamu sudah menyelesaikan satu putaran penuh alur kerja PyTorch. Latihan berikut seluruhnya berasal dari kode yang ditulis
di bab ini, jadi tidak ada hal yang belum dibahas.

## Latihan

Kerjakan sendiri terlebih dahulu di notebook Colab baru. Kamu boleh membuka catatan dan kode di bab ini sebagai rujukan,
tetapi cobalah menulisnya sendiri. Baru lihat contoh solusi jika benar-benar buntu.

1. **Buat dataset garis lurus** dengan rumus regresi linear. Pilih `weight` dan `bias` sendiri, misalnya 0.1 dan 0.2.
2. **Bagi data** menjadi training set (80%) dan test set (20%), lalu visualisasikan.
3. **Bangun model** dengan membuat subclass `nn.Module`, baik dengan parameter manual maupun `nn.Linear`.
4. **Pilih loss function dan optimizer**, lalu tulis training loop dan testing loop. Pantau loss data latih dan data uji.
5. **Buat prediksi** dengan `torch.inference_mode()` dan plot hasilnya. Seberapa dekat parameter model dengan
   `weight` dan `bias` yang kamu pilih?
6. **Simpan `state_dict`** model, lalu muat ke instance baru dan periksa bahwa prediksinya sama.

Gunakan kode device agnostic agar semuanya jalan di GPU jika tersedia.

## Bacaan tambahan

- Penjelasan matematis gradient descent dan backpropagation (rangkaian video 3Blue1Brown).
- Tutorial *Saving and Loading Models* di dokumentasi PyTorch. Cari tahu kelebihan dan kekurangan menyimpan
  seluruh model dibanding hanya `state_dict`.
- *PyTorch Cheat Sheet* di situs resmi PyTorch.
- Dokumentasi `torch.nn` untuk loss function, dan `torch.optim` untuk optimizer.
- Artikel tentang apa yang sebenarnya terjadi di dalam `torch.nn` (dari Jeremy Howard).

## Jangan minder

Merasa belum cukup bagus, atau merasa semuanya terlalu rumit, adalah bagian dari proses belajar. Perasaan itu hanya
berarti kamu belum sampai di sana, dan itu wajar karena keterampilan yang berharga memang butuh waktu dan latihan.
Anggap itu tanda bahwa kamu sedang mengembangkan kemampuan.

Salah satu cara belajar yang efektif adalah mengajarkan atau membantu orang lain dengan apa yang sudah kamu
pelajari, walau belum 100% yakin. Menjelaskan dengan kata-katamu sendiri membuat pemahamanmu lebih kuat.

## Rangkuman bab

Yang sudah dibahas di bab ini:

- Alur kerja PyTorch: data, model, training, prediksi, simpan, dan muat.
- Membuat data dengan rumus regresi linear, membaginya menjadi training dan test set, lalu memvisualisasikannya.
- Membangun model dengan `nn.Module` (parameter manual dan `nn.Linear`), memeriksa isinya, dan membuat prediksi
  dengan `inference_mode`.
- Loss function (`nn.L1Loss`), optimizer (`torch.optim.SGD`), learning rate, dan intuisi gradient descent serta backpropagation.
- Training loop dan testing loop, memantau kurva loss, dan melatih lebih lama.
- Menyimpan dan memuat `state_dict`.
- Menyatukan semuanya dengan kode device agnostic.
