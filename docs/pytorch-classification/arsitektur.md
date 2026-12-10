# Arsitektur Klasifikasi

## Learning objectives

- Mengenal komponen arsitektur umum neural network untuk klasifikasi.
- Membedakan pengaturan untuk klasifikasi biner dan multiclass.
- Mengenal sekilas fungsi aktivasi, loss function, dan optimizer untuk klasifikasi.

Sub-bab ini hanya gambaran. Hampir semua istilah di bawah dijelaskan lagi saat muncul di kode.

## Tabel arsitektur

| Komponen | Klasifikasi biner | Klasifikasi multiclass |
| --- | --- | --- |
| **Input layer shape** (`in_features`) | Jumlah fitur | Sama |
| **Hidden layer(s)** | Bergantung masalah, jumlahnya bebas | Sama |
| **Neuron per hidden layer** | Bergantung masalah (hyperparameter) | Sama |
| **Output layer shape** (`out_features`) | 1 (satu kelas atau kelas lainnya) | 1 per kelas |
| **Hidden layer activation** | Biasanya ReLU (*rectified linear unit*), bisa yang lain | Sama |
| **Output activation** | Sigmoid (`torch.sigmoid`) | Softmax (`torch.softmax`) |
| **Loss function** | Binary cross entropy (`torch.nn.BCELoss`) | Cross entropy (`torch.nn.CrossEntropyLoss`) |
| **Optimizer** | SGD (`torch.optim.SGD`) atau Adam (`torch.optim.Adam`) | Sama |

## Penjelasan

**Input layer shape.** Ditentukan oleh `in_features`, sama dengan jumlah fitur. Misal untuk memprediksi apakah seseorang
mengidap penyakit jantung, fitur bisa berupa usia, jenis kelamin (0 atau 1, karena harus numerik), tinggi, berat,
dan status merokok (0 atau 1), jadi ada lima fitur. Ini hyperparameter karena kita yang menentukan fiturnya. Pada
contoh gambar tadi, `in_features` bisa 3 untuk jumlah color channels.

**Hidden layers.** Setiap layer adalah operasi matematika, dan di PyTorch ditulis dengan layer-layer seperti
`nn.Linear` dan `nn.ReLU`. Semua yang ada di `torch.nn` pada dasarnya adalah layer. Jumlahnya bebas. Misalnya arsitektur
ResNet ada yang berlapis 34, dan ada yang 152.

**Neuron per hidden layer.** Ditentukan oleh `out_features`. Setiap lingkaran di gambar neural network adalah satu
neuron, yaitu satu operasi matematika. Jika kita meminta 100 neuron, PyTorch membuatkan 100 neuron di balik layar.
Karena itu penjelasan dengan kode lebih fleksibel daripada gambar.

**Output layer shape.** Pada klasifikasi biner, 1 (satu kelas atau kelas lain). Pada multiclass, satu per kelas.
Misalnya 3 untuk makanan, orang, atau anjing.

**Hidden layer activation.** ReLU adalah fungsi aktivasi **non-linear**. PyTorch punya banyak aktivasi non-linear. Kita
sudah tahu garis linear itu garis lurus, jadi bayangkan seperti apa garis non-linear. Itu akan menjadi senjata penting.

**Output activation.** Sigmoid untuk klasifikasi biner dan softmax untuk multiclass.

**Loss function.** Mengukur seberapa salah prediksi model dibanding prediksi ideal. Untuk biner dipakai binary cross
entropy, dan untuk multiclass dipakai cross entropy.

**Optimizer.** SGD (*stochastic gradient descent*) sudah pernah kita pakai. Pilihan umum lain adalah Adam. Paket
`torch.optim` punya lebih banyak pilihan.

## Contoh susunan

Jaringan pada contoh di materi ini disusun dari layer berurutan, misalnya `nn.Linear`, `nn.ReLU`, lalu `nn.Linear`.
Disebut *sequential* karena data melewati setiap langkah satu per satu. Jaringan dengan tiga output feature (makanan,
orang, atau anjing) adalah masalah multiclass karena ada lebih dari dua pilihan.

Untuk contoh Food Vision, input bisa berupa foto sushi, steak, atau pizza, dan outputnya tiga fitur: satu probabilitas
prediksi per kelas.

Sekarang cukup teorinya. Saatnya menulis kode.

## Ringkasan

- Komponen: input layer, hidden layer, output layer, fungsi aktivasi, loss function, dan optimizer.
- Output layer: 1 untuk biner, satu per kelas untuk multiclass.
- Aktivasi output: sigmoid untuk biner, softmax untuk multiclass.
- Loss: binary cross entropy untuk biner, cross entropy untuk multiclass.
- ReLU adalah aktivasi hidden layer non-linear yang umum dipakai.
