# Tiga Pertanyaan

## Learning objectives

- Mengetahui tiga pertanyaan yang perlu dijawab sebelum deploy.
- Menerapkannya pada FoodVision Mini.

## Mulai dari tujuan, lalu mundur

Ada banyak cara men-deploy model, sehingga pemula sering bingung mulai dari mana. Caranya: tentukan dulu **skenario paling ideal**, lalu bekerja mundur dari sana.

Tiga pertanyaan yang berguna:

1. **Apa skenario deployment yang paling ideal?**
2. **Model akan ditempatkan di mana?**
3. **Bagaimana model akan berfungsi?**

Pertanyaan lain tentu masih ada, dan urutannya tidak harus kaku.

## 1. Skenario paling ideal

Untuk FoodVision Mini, skenario paling ideal adalah:

- **Selalu benar.** Setiap kali seseorang memotret makanan, tebakannya tepat.
- **Sangat cepat.** Bayangkan secepat cahaya.

Apakah itu mungkin? Hampir tidak. Model machine learning bekerja dengan probabilitas, dan komputer selalu butuh waktu walaupun sedikit.
Namun skenario ideal ini menjadi **arah** yang kita tuju. Kecepatan penting karena aplikasi yang lambat itu membosankan.

## 2. Model ditempatkan di mana?

| Pilihan | Artinya |
|---|---|
| **On device** (di *edge*) | Model berada di perangkat yang dipakai, misalnya di ponsel |
| **Cloud** | Model berada di komputer lain (server di pusat data) yang diakses lewat internet |

## 3. Bagaimana model berfungsi?

| Pilihan | Artinya |
|---|---|
| **Online** (real time) | Foto dikirim, prediksi langsung kembali |
| **Offline** (batch) | Misalnya sepuluh foto dikumpulkan, lalu prediksinya keluar satu jam kemudian |

Sebenarnya kita sudah terbiasa dengan cara offline: saat training, contoh data diproses per batch.

Pilihan-pilihan ini juga bisa dicampur. Contohnya, model kecil berjalan di ponsel, dan bila hasilnya kurang baik, permintaan dialihkan ke model besar di cloud.
Contoh lain: prediksi dibuat secara real time, sedangkan pelatihan ulang model dijalankan secara offline.

## Ringkasan

- Tanyakan: apa idealnya, di mana modelnya, dan bagaimana fungsinya.
- Ideal FoodVision Mini: akurat dan cepat.
- Lokasi: on device atau cloud. Fungsi: online atau offline.
