# Online atau Offline

## Learning objectives

- Membedakan prediksi online dan offline.
- Mengenali kasus yang cocok untuk masing-masing.

## Dua cara membuat prediksi

| | Online | Offline |
|---|---|---|
| Nama lain | real time, *synchronous* | batch, *asynchronous* |
| Kapan prediksi keluar | Segera setelah data masuk | Belakangan, sesuai jadwal |
| Dioptimalkan untuk | **latency rendah** (cepat menjawab) | **throughput tinggi** (memproses banyak data sekaligus) |

!!! info "Istilah: throughput"
    **Throughput** adalah jumlah data yang bisa diproses dalam satu satuan waktu.

## Contoh prediksi online

- **FoodVision Mini:** foto diunggah, jawaban "pizza" langsung muncul.
- **Deteksi penipuan:** tidak masuk akal kalau pembeli di toko harus menunggu satu jam agar kartunya diperiksa.
- **Deteksi spam:** email atau SMS diperiksa begitu masuk.
- **Penerjemahan** seperti Google Translate.
- **Mobil menyetir sendiri:** terlambat berarti bahaya.

## Contoh prediksi offline

- **Aplikasi foto di iPhone:** foto dikelompokkan (pantai, keluarga, wajah) saat ponsel sedang diisi daya. Dengan begitu baterai tidak terkuras dan ponsel tidak terasa lambat saat dipakai.
- **Sistem rekomendasi** seperti YouTube atau Netflix: rekomendasi bisa dibuat ulang tiap 10 menit, tiap 4 jam, atau sekali sehari.
- **Pengindeksan video:** menganalisis topik yang dibahas dalam video.
- **Training model.**

Tabel semacam ini diadaptasi dari buku *Designing Machine Learning Systems* karya Chip Huyen (terutama bab 7), yang layak dibaca bila ingin mendalami deployment.

## Ringkasan

- Online: butuh jawaban sekarang.
- Offline: jawaban boleh datang belakangan.
- Keduanya bisa dipakai bersamaan dalam satu produk.
