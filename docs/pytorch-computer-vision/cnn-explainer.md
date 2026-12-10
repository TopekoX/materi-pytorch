# Model CNN

## Learning objectives

- Mengenal ciri CNN dan susunannya (blok konvolusi dan classifier).
- Mengenal situs CNN Explainer dan arsitektur TinyVGG.
- Memahami bahwa lebih banyak layer berarti lebih banyak kesempatan menemukan pola.

Eksperimen pemodelan ketiga kita adalah **Model 2: convolutional neural network (CNN)**. CNN juga dikenal sebagai *ConvNet*, dan
terkenal karena kemampuannya menemukan pola pada data visual.

## Arsitektur CNN

Polanya sama seperti yang sudah dibahas di sub-bab "Apa itu CNN":

- **Input layer**: seperti model deep learning mana pun, kita memasukkan data.
- **Hidden layer**: pada CNN berupa **convolutional layer**, sering disertai **aktivasi non-linear** dan kadang **pooling layer**.
- **Output layer**: biasanya layer linear.

Nilai-nilai tiap layer bergantung pada masalah yang dikerjakan. Kode yang akan kita tulis sangat mirip dengan model PyTorch
sebelumnya, bedanya pada **jenis layer** yang dipakai.

Alurnya, misalnya: sebuah gambar diubah menjadi tensor (merah, hijau, biru), dilewatkan ke kombinasi layer konvolusi, ReLU, dan
pooling, lalu keluar lewat output layer linear yang menghasilkan satu nilai per kelas. Jangan terlalu terpaku pada urutan layer,
karena kombinasinya sangat beragam, dan riset tentang cara terbaik menyusunnya terus bermunculan. Yang lebih penting adalah
prinsipnya: bagaimana mengubah input menjadi output ideal.

Untuk membuat CNN lebih **dalam** (inilah asal kata *deep* pada deep learning), tambahkan lebih banyak layer. Makin banyak layer,
makin banyak kesempatan model menemukan pola. Setiap layer menjalankan kombinasi operasi matematika yang berbeda pada data, dan
tiap layer menerima input dari layer sebelumnya. (Ada jaringan lanjutan yang memakai input dari layer yang lebih jauh, disebut
*residual connection*, tetapi itu di luar cakupan sekarang.)

## CNN Explainer

Situs favorit untuk mempelajari CNN adalah **CNN Explainer**. Bagian dari bacaan tambahan: luangkan sekitar 20 menit untuk
mengklik dan menjelajahi seluruh situs itu sendiri. Di sana ada gambar masukan (misalnya pizza), lalu rangkaian layer: konvolusi,
ReLU, konvolusi, ReLU, max pool, dan seterusnya. Arsitektur ini berjalan langsung di browser.

Beberapa hal yang bisa kamu lihat:

- Gambar dipecah menjadi tiga kanal warna (merah, hijau, biru), lalu melewati tiap layer.
- Output punya **sepuluh kelas**. Jika kelasnya 100, angka itu diubah menjadi 100, sedangkan bagian lainnya relatif sama. Kelas
  dengan nilai output tertinggi adalah prediksi (untuk gambar pizza, kelas pizza; untuk espresso, kelas espresso).
- Klik pada layer konvolusi: ada input gambar berukuran 64 × 64 × 3 (di situs itu **color channels last**), serta sebuah
  **kernel** (juga disebut **filter**) yang bergeser di atas nilai piksel gambar, mencari pola kecil yang rumit. Angka di tengah
  yang berubah-ubah adalah operasi matematika saat kernel bergeser.
- Ada sepuluh hidden unit, masing-masing mempelajari fitur yang berbeda. Keindahan sekaligus "kutukan" deep learning: kita
  **tidak** mengendalikan apa yang dipelajari masing-masing unit. Keajaibannya, model menemukan sendiri apa yang terbaik.

Kita akan mereplikasi arsitektur ini dengan kode PyTorch. Jika ingin intuisi dan matematika di baliknya, situs itu dan
sumber-sumber lain adalah bacaan tambahan yang baik.

## Mereplikasi arsitektur yang sudah ada

Praktik yang sangat umum di machine learning: menemukan arsitektur yang diketahui bekerja pada suatu masalah, lalu mereplikasinya
dengan kode dan mencobanya pada masalah kita sendiri. Itu yang akan dilakukan pada sub-bab berikutnya.

## Ringkasan

- CNN (ConvNet) unggul dalam menemukan pola pada data visual.
- Susunan: input layer, hidden layer (konvolusi, aktivasi, pooling), dan output layer linear.
- Lebih banyak layer berarti model lebih dalam dan punya lebih banyak kesempatan menemukan pola.
- CNN Explainer adalah situs yang baik untuk memahami CNN secara visual (sebagai bacaan tambahan).
