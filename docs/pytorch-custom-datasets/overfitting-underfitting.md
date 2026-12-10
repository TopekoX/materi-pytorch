# Overfitting dan Underfitting

## Learning objectives

- Mengenali kurva loss yang ideal, *underfitting*, dan *overfitting*.
- Mengetahui cara mengurangi overfitting dan underfitting.
- Memahami keseimbangan di antara keduanya.

Kurva loss adalah salah satu cara paling berguna untuk memecahkan masalah model. Tren yang diinginkan: loss **turun** dari waktu ke waktu, dan metrik evaluasi seperti akurasi **naik**.
Panduan *Interpreting Loss Curves* (misalnya dari Google) adalah bacaan tambahan yang bagus, karena kurva bisa punya banyak bentuk: naik turun tidak karuan, loss meledak, metrik saling
bertentangan, loss uji lebih tinggi daripada loss latih, atau model macet (loss tidak turun).

![Underfitting, overfitting, dan kurva yang pas](../assets/images/loss-curves.svg)

## Tiga bentuk utama

- **Underfitting**: loss pada data latih dan data uji masih bisa lebih rendah. Pada model kita, loss masih ingin lebih rendah dan akurasi ingin lebih tinggi, jadi modelnya tampak underfitting.
  Mungkin perlu dilatih lebih lama (misalnya 10 sampai 20 epoch) untuk melihat apakah tren menurunnya berlanjut.
- **Overfitting**: loss latih **lebih rendah** daripada loss uji. Model mempelajari data latih terlalu baik, sehingga loss data latih turun, tetapi pembelajaran itu tidak tercermin pada data uji.
  Model menghafal pola pada data latih yang tidak bisa digeneralisasi. Ibarat belajar ujian akhir dengan menghafal materi kuliah (data latih): saat soal ujian (data uji) berbeda dari yang dihafal,
  kamu tidak bisa menyesuaikan diri.
- **Pas** (zona Goldilocks): loss latih dan loss uji turun dengan laju yang mirip. Biasanya loss latih sedikit lebih rendah daripada loss uji, karena model terpapar data latih dan belum pernah
  melihat data uji. Kurva yang semulus ini jarang; biasanya agak bergelombang.

Selain set latih dan uji, kamu bisa memakai set validasi.

## Mengurangi overfitting

Tujuannya: model berkinerja sama baiknya pada data latih dan data uji. Cara-cara (semuanya punya catatan: tidak selalu berhasil):

- **Tambah data.** Data latih lebih besar memberi model lebih banyak contoh dan kesempatan mempelajari pola yang bisa digeneralisasi.
- **Data augmentation.** Membuat data latih lebih sulit dipelajari.
- **Data yang lebih baik.** Bukan hanya lebih banyak. Jika kualitas data meningkat, model bisa mempelajari pola yang lebih general.
- **Transfer learning.** Mengambil pola yang sudah dipelajari model lain (misalnya model di `torchvision.models` yang sudah dilatih pada dataset ImageNet berisi jutaan gambar) lalu
  menyesuaikannya dengan masalahmu. Ini dibahas di bab selanjutnya.
- **Sederhanakan model.** Biasanya dengan mengurangi layer atau hidden unit (misalnya dari 10 layer menjadi 5, atau dari 100 hidden unit menjadi 50). Dengan mengurangi kompleksitas, kamu
  "memaksa" model memakai yang ada sebaik-baiknya agar polanya bisa digeneralisasi.
- ***Learning rate decay*.** Learning rate adalah seberapa besar optimizer memperbarui bobot tiap langkah. Dengan *scheduling*, learning rate diturunkan dari waktu ke waktu
  (lihat *learning rate scheduler* di PyTorch). Ibarat mengambil koin di sela sofa: saat jauh kamu mengambil langkah besar, tetapi makin dekat, langkahnya makin kecil agar koin tidak jatuh
  lebih dalam. Makin dekat ke konvergensi, makin rendah learning rate-nya.
- ***Early stopping*.** Pantau galat uji. Sebelum galat uji mulai naik, hentikan training atau simpan bobot pada saat loss terendah. Kamu bisa membiarkan model berlatih lama, dan jika galat uji
  naik beberapa langkah berturut-turut, kembali ke titik terbaik.

## Mengurangi underfitting

- **Tambah layer atau unit** untuk meningkatkan kemampuan belajar model.
- **Ubah learning rate.** Mungkin learning rate terlalu tinggi sehingga model tidak belajar dengan baik.
- **Latih lebih lama** (lebih banyak epoch), supaya model punya lebih banyak kesempatan melihat data. Tetapi jika terlalu lama, galat uji bisa naik dan model mulai overfitting.
- **Transfer learning**, yang membantu overfitting maupun underfitting.
- **Kurangi regularisasi.** Regularisasi menahan model untuk mencegah overfitting. Jika terlalu banyak, model bisa underfit.

## Keseimbangan

Machine learning adalah keseimbangan antara underfitting dan overfitting. Jika kamu terlalu berusaha mengurangi underfitting, kamu bisa mulai overfitting, dan sebaliknya. Ini salah satu hal
paling menarik di machine learning, dan bidang riset yang sangat aktif. Kurva loss membantu mengevaluasi performa model dari waktu ke waktu dan menilai apakah model underfitting atau overfitting.
Kita mengincar kurva yang "pas". Mungkin tidak persis, tetapi kita terus berusaha sedekat mungkin.

Pada eksperimen berikutnya kita mencoba model dengan data augmentation, walaupun `model_0` tampaknya underfitting. Dengan pengetahuan ini: jika kamu ingin meningkatkan kemampuan belajar model
pada data latih, apa yang akan kamu lakukan? Melatih lebih lama, menambah layer, atau menambah hidden unit? Pikirkan dahulu.

## Ringkasan

- Underfitting: loss masih bisa lebih rendah. Overfitting: loss latih lebih rendah daripada loss uji. Pas: keduanya turun dengan laju mirip.
- Mengurangi overfitting: tambah data, augmentasi, data lebih baik, transfer learning, sederhanakan model, learning rate decay, early stopping.
- Mengurangi underfitting: tambah layer atau unit, ubah learning rate, latih lebih lama, transfer learning, kurangi regularisasi.
- Keseimbangan antara keduanya adalah tema yang menyertai seluruh perjalanan machine learning.
