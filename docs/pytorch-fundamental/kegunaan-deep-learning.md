# Kegunaan Deep Learning

## Learning objectives

- Mengenali masalah yang cocok diselesaikan dengan deep learning.
- Mengenali situasi di mana deep learning biasanya kurang cocok.

## Mengulang aturan nomor 1

Aturan nomor 1 machine learning dari Google pada dasarnya berbunyi: jika tidak perlu, jangan dipakai.
Lalu untuk apa ML atau deep learning sebaiknya dipakai?

!!! note "ML dan deep learning"
    Di materi ini istilah *deep learning* dan *machine learning* dipakai bergantian.
    Definisi tidak terlalu dipersoalkan: keduanya cukup mirip.

## Deep learning cocok untuk


1. **Masalah dengan daftar aturan yang panjang.**
   Pendekatan tradisional: ada input data, kita menulis daftar aturan untuk memprosesnya, lalu
   muncul output. Kalau daftar aturannya sangat panjang, seperti aturan mengemudi yang bisa ribuan
   atau jutaan, ML dan deep learning bisa membantu. Pada dunia mobil self-driving,
   keduanya kini menjadi pendekatan *state of the art*.
2. **Lingkungan yang terus berubah.**
   Deep learning bisa terus belajar jika perlu, sehingga bisa beradaptasi dengan skenario baru.
   Jika data pelatihan diperbarui, model bisa menyesuaikan diri dengan data baru di masa depan.
   Mirip dengan mengemudi: kita hafal lingkungan rumah sendiri, tapi di tempat baru kita
   memakai dasar yang sudah dikuasai lalu menyesuaikan diri.
3. **Menemukan wawasan (*insight*) dalam kumpulan data yang besar.**

**Contoh**: dataset Food101, berisi gambar 101 jenis makanan. Bayangkan membuat aplikasi yang bisa
mengenali foto makanan. Daftar aturan untuk membedakan 101 jenis makanan akan sangat panjang,
karena setiap makanan butuh aturan sendiri. Untuk satu makanan saja, misalnya pisang, kita harus
menuliskan seperti apa pisang itu *dan* seperti apa segala sesuatu yang bukan pisang.

## Deep learning kurang cocok (biasanya) untuk


!!! note "Kata kunci: *biasanya*"
    Ini bergantung pada masalahnya. Deep learning sudah sangat kuat dan bisa berubah di masa depan,
    jadi tetaplah berpikiran terbuka.

1. **Saat butuh *explainability*.**
   Pola yang dipelajari model deep learning berupa banyak angka yang disebut *weights* dan *biases*
   (dibahas nanti). Angka-angka itu biasanya tidak bisa ditafsirkan manusia. Model bisa punya jutaan,
   puluhan juta, ratusan juta, miliar, bahkan triliunan parameter. Parameter di sini berarti angka atau
   pola di dalam data. Melihat daftar jutaan angka jelas sulit dipahami.
2. **Saat pendekatan tradisional lebih baik.**
   Sesuai aturan nomor 1 Google: jika kebutuhan bisa dipenuhi dengan sistem berbasis aturan sederhana,
   mungkin tidak perlu ML atau deep learning.
3. **Saat error tidak bisa diterima.**
   Output model deep learning tidak selalu bisa diprediksi. Model deep learning bersifat
   *probabilistik*: saat memprediksi, ia membuat "taruhan" berdasarkan probabilitas. Pada sistem
   berbasis aturan, output-nya hampir selalu bisa diketahui. Kalau error probabilistik tidak
   boleh terjadi, sebaiknya kembali ke sistem berbasis aturan sederhana.
4. **Saat data tidak banyak.**
   Model deep learning biasanya butuh data yang cukup banyak agar hasilnya bagus.

!!! tip "Hal yang bisa dicari sendiri"
    Kata *biasanya* dipakai karena ada teknik untuk mendapat hasil bagus tanpa data yang sangat banyak,
    dan ada cara membuat model bisa direproduksi sehingga hasilnya bisa diprediksi, lewat banyak pengujian.
    Cari tahu sendiri dengan kata kunci seperti *deep learning explainability* atau contoh
    *machine learning vs deep learning*.

## Ringkasan

- Deep learning cocok untuk aturan yang panjang, lingkungan yang berubah, dan data besar.
- Deep learning biasanya kurang cocok jika butuh *explainability*, aturan sederhana sudah cukup,
  error tidak boleh terjadi, atau data sedikit.
- Aturan nomor 1 tetap berlaku: jika sistem berbasis aturan sederhana cukup, pakai itu.
