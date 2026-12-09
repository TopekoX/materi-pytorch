# Cakupan PyTorch

## Learning objectives

- Mengetahui apa saja yang dibahas di modul dasar PyTorch.
- Mengenal alur kerja enam langkah yang dipakai sepanjang materi.

## Mencari jawaban itu wajar

Saat muncul pertanyaan seperti "apa itu tensor?", langkah yang dianjurkan adalah mencarinya di Google.
Tensor adalah konsep umum yang tidak hanya milik PyTorch, jadi hasilnya bisa berupa artikel Wikipedia
atau video penjelasan. Mencari jawaban seperti ini bukan hanya boleh, tapi **dianjurkan**:
seorang machine learning engineer sehari-hari menulis kode, dan jika ada yang belum diketahui
(termasuk pesan error) ia langsung mencarinya di mesin pencari.

## Yang dibahas di modul ini

Modul ini membahas dasar-dasar PyTorch, terutama **tensor** dan **operasi tensor**. Ingat: neural network
adalah tentang input berupa tensor, operasi pada tensor itu, lalu output. Selanjutnya kita akan:

- Memproses data awal dan mengubahnya menjadi tensor (encoding angka).
- Membangun dan memakai model deep learning (neural network) yang sudah dilatih sebelumnya.
- *Fit* model ke data, yaitu menulis kode agar model mempelajari pola dari data yang sudah diproses.
- Membuat prediksi dengan model (memakai pola dari masa lalu untuk memprediksi masa depan).
- Mengevaluasi prediksi model.
- Menyimpan dan memuat model, misalnya untuk dipindahkan ke aplikasi.
- Memakai model yang sudah dilatih untuk memprediksi data kita sendiri (data kustom).

!!! quote "Seperti koki, bukan kimiawan"
    Kimiawan harus presisi, sedangkan koki bekerja dengan kira-kira: sedikit garam, sedikit mentega,
    lalu dicicipi. Machine learning sedikit keduanya: sebagian sains, sebagian seni.

## Alur kerja

![Alur kerja PyTorch](../assets/images/pytorch-workflow.svg)

1. **Siapkan data.**
2. **Bangun atau pilih model** yang sesuai dengan masalah.
    - 2.1 Pilih *loss function* dan *optimizer* (akan dibahas nanti).
    - 2.2 Buat *training loop*. Ini satu paket dengan langkah 2, makanya diberi nomor 2.1 dan 2.2.
3. **Fit model ke data dan buat prediksi.** Misalnya pada klasifikasi gambar ramen atau spaghetti:
   bagaimana memasukkan gambar ke neural network untuk mendapat gambaran isi gambar itu.
4. **Evaluasi model**: apakah prediksinya bagus?
5. **Tingkatkan lewat eksperimen.** Machine learning sangat eksperimental, sebagian seni, sebagian sains.
6. **Simpan dan muat ulang model** yang sudah dilatih.

Urutannya hanya memudahkan pemahaman. Langkah-langkah ini bisa dicampur sesuai tahap pekerjaan.

## Ringkasan

- Modul ini fokus pada tensor dan operasi tensor, lalu meluas ke alur kerja lengkap.
- Alur enam langkah: data, model, fit dan prediksi, evaluasi, eksperimen, simpan dan muat.
