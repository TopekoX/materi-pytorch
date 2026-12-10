# Apa itu CNN

## Learning objectives

- Memahami apa itu convolutional neural network (CNN).
- Mengenali layer-layer penyusun CNN yang umum.
- Memahami bahwa susunan CNN bisa sangat bervariasi.

Pada sub-bab sebelumnya kita melihat bahwa CNN adalah model deep learning yang sangat baik mengenali pola pada gambar.
Pertanyaannya: apa itu CNN?

Singkatan CNN di sini berarti *convolutional neural network*, bukan situs berita. Sumber penjelasan tentang CNN
sangat banyak (panduan lengkap, video, gambar). Mana yang terbaik adalah yang paling kamu pahami. Materi ini
berorientasi **kode dulu**: kita akan paham dengan menulis dan menjalankan kodenya.

![Arsitektur CNN yang umum](../assets/images/cnn-architecture.svg)

## Arsitektur CNN yang umum

Berikut salah satu arsitektur umum CNN. Ini kode PyTorch yang nanti akan kita bangun, dan setiap layer punya parameter yang
nanti kita sesuaikan dengan masalah kita.

| Layer | Fungsi |
| --- | --- |
| **Input layer** | Menerima input. Perlu ditentukan jumlah kanal (`in_channels`) dan bentuk inputnya, karena bentuk input dan output harus selaras dengan masalah dan model |
| **Convolutional layer** | Menjalankan operasi matematika berupa *jendela yang bergeser* (konvolusi) di atas gambar atau tensor untuk menemukan pola |
| **Aktivasi non-linear** | Diperlukan karena data biasanya tidak hanya berupa garis lurus. Kita butuh garis lurus dan tidak lurus untuk menggambar pola |
| **Pooling layer** | Meringkas hasil dari layer sebelumnya |
| **Output layer** (linear) | Mengubah keluaran menjadi bentuk yang kita inginkan, yaitu jumlah kelas |

Polanya sama seperti jaringan lain: ada input layer, beberapa hidden layer yang melakukan operasi matematika pada data,
lalu output layer yang mengubah hasilnya ke bentuk yang diinginkan. Gambar masuk, melewati semua layer (nanti disusun dengan
`nn.Sequential`), lalu method `forward` mengembalikan nilai yang bisa dikonversi menjadi nama kelas. Hasil itu
kemudian dapat dihubungkan ke aplikasi computer vision.

## Apa yang terjadi di convolutional layer?

Seperti layer lain di jaringan saraf, layer ini melakukan operasi pada data masukan. Menurut dokumentasi `nn.Conv2d`,
output layer sama dengan **bias** ditambah jumlah dari **bobot** (*weight*) yang dikalikan input di setiap kanal.
Jadi, di sini kita juga bertemu dengan bias (vektor) dan bobot (matriks), seperti pada layer linear. Detail
matematisnya bisa kamu dalami sendiri. Yang perlu diketahui sekarang: kita akan memakai kode dari `torch.nn` dan
menyesuaikan hyperparameter-nya dengan masalah kita. Operasinya akan terlihat jelas saat kita menulis kodenya.

## Catatan penting

Arsitektur di atas disebut "umum" dengan alasan: arsitektur seperti ini terus berubah, dan ini adalah CNN yang
paling dasar. Seiring waktu kamu akan belajar membangun model yang lebih rumit, dan juga **memakai** model yang sudah
ada, seperti yang dibahas di bab *transfer learning* nanti.

Ada hampir tak terbatas cara menumpuk layer CNN. Gambar di atas hanya memperlihatkan satu contoh.

Cara terbaik berlatih adalah dengan menulis kodenya. Sub-bab berikutnya langsung ke notebook.

## Ringkasan

- CNN = *convolutional neural network*, model yang baik untuk menemukan pola pada gambar.
- Susunan umumnya: input layer, convolutional layer, aktivasi non-linear, pooling layer, lalu output layer linear.
- Convolutional layer menjalankan operasi jendela bergeser dengan bobot dan bias.
- Ada banyak cara menyusun CNN; contoh ini hanya salah satunya.
