# Apa itu Deployment

## Learning objectives

- Memahami arti deployment model machine learning.
- Mengetahui mengapa model perlu di-deploy.
- Melihat posisi deployment di dalam alur kerja PyTorch.

## Apa itu deployment model?

**Deployment model machine learning** adalah membuat model kita **bisa dipakai oleh orang lain atau oleh sesuatu yang lain**.

Sampai sejauh ini, model yang kita latih hanya bisa kita pakai sendiri di dalam notebook. Ada dua pihak yang bisa kita layani:

| Pihak | Contoh |
|---|---|
| **Orang lain** | Seseorang memotret makanannya dengan ponsel, lalu model kita (FoodVision Mini) menebak apakah itu pizza, steak, atau sushi |
| **Sesuatu yang lain** (program atau aplikasi lain) | Sistem pembayaran memanggil model untuk memeriksa apakah transaksi kartu kredit itu penipuan atau bukan |

Kedua hal itu bisa bercampur. Pada contoh kartu kredit, yang memanggil model adalah program, tetapi ujungnya orang juga yang merasakan akibatnya ketika transaksi diblokir.
Begitu juga sebaliknya: saat FoodVision Mini salah menebak sushi padahal fotonya steak, gambar itu bisa dikirim ke program lain yang memperbarui dataset.

!!! info "Istilah: inference"
    **Inference** adalah saat model yang sudah dilatih dipakai untuk membuat prediksi pada data baru. Ini berbeda dengan **training**, yaitu saat model belajar.

## Mengapa model perlu di-deploy?

Ada satu pertanyaan yang menarik: *kalau sebuah model tidak pernah keluar dari notebook, apakah model itu benar-benar ada?*

Selama ini kita mengenal tiga kumpulan data: **training set**, **validation set**, dan **test set**. Sekarang tambahkan yang keempat: **dunia nyata**.

Nilai yang bagus pada training set dan test set memang menyenangkan, tetapi tujuan kita sebenarnya adalah memakai model di dunia nyata.
Di dunia nyata itulah sering muncul masalah yang tidak terlihat di test set, dan kita hanya bisa menemukannya kalau model sudah di-deploy.

## Deployment di dalam alur kerja

Alur kerja yang sudah kita pakai berkali-kali adalah: siapkan data, buat atau pilih model, latih, evaluasi, perbaiki lewat eksperimen, lalu simpan model.
Sekarang kita menambahkan satu langkah lagi: **deploy dan monitor**.

![Alur kerja PyTorch dengan langkah deploy dan monitor yang membentuk putaran](../assets/images/deploy-workflow.svg)

!!! info "Istilah: monitor"
    **Monitor** berarti terus memantau kinerja model setelah dipakai di dunia nyata.

Kalau saat dipantau ditemukan masalah, kita mengumpulkan data tambahan atau memperbarui model, lalu mengulang alur dari awal. Jadi alur ini adalah **putaran**, bukan garis lurus.

## MLOps

Langkah menyiapkan data sampai melatih model biasanya disebut **machine learning** atau **data science**. Setelah masuk ke deploy dan monitor, istilahnya menjadi
**MLOps** (*machine learning operations*) atau **machine learning engineering**: kumpulan praktik untuk menempatkan dan merawat model di **produksi** secara andal dan efisien.

!!! info "Istilah: produksi (production)"
    Model disebut berada di **produksi** ketika sudah tersedia untuk dipakai orang atau program lain.

Kalau membaca paper dan menulis ulang kodenya adalah bagian dari menjadi machine learning engineer, bagian lainnya adalah **membangun infrastruktur**, yaitu kode di sekitar model
dan langkah pengolahan datanya. Kode untuk deploy model termasuk di dalamnya.

## Ringkasan

- Deployment = membuat model bisa dipakai orang lain atau program lain.
- Dunia nyata adalah "test set keempat".
- Alur kerja mendapat langkah baru, deploy dan monitor, yang membentuk putaran.
- Bagian ini termasuk MLOps.
