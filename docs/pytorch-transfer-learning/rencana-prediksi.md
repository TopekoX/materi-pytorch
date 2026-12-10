# Rencana Prediksi pada Gambar

## Learning objectives

- Mengingat syarat format data saat prediksi: bentuk, tipe data, device, dan transformasi.
- Merencanakan fungsi `pred_and_plot_image` langkah demi langkah.

Kita sudah mengevaluasi model secara kuantitatif (kurva loss dan akurasi uji). Sekarang bagian paling seru: membuat prediksi pada gambar data uji dan data kustom. Ingat motto penjelajah data:
**visualisasikan, visualisasikan, visualisasikan**.

## Yang harus diperhatikan

Saat memprediksi data uji atau data kustom, semuanya soal format:

1. **Bentuk sama** dengan data latih model. Ukuran bisa diubah, tetapi agar performa mirip dengan saat training, bentuk data harus sama.
2. **Tipe data sama**.
3. **Device sama** dengan model.
4. **Transformasi sama**. Karena data latih kita ditransformasi, data uji dan data kustom idealnya ditransformasi dengan cara yang sama.

Tentu ini ada pengecualian, tetapi untuk menghindari error dan mendapat performa yang mirip dengan hasil training, lakukan langkah-langkah ini.

## Rencana fungsi

Fungsi ini mirip `pred_and_plot_image` di bab Custom Datasets, dengan beberapa perubahan. Langkahnya:

1. Menerima model terlatih, daftar nama kelas (untuk memetakan prediksi ke nama), path gambar target, ukuran gambar, transformasi, dan device.
2. Membuka gambar dengan PIL (`Image.open`).
3. Membuat transformasi jika belum diberikan, agar gambar selalu ditransformasi.
4. Memastikan model ada di device target.
5. Mengubah model ke mode evaluasi (`model.eval()`) agar siap inferensi; ini juga mematikan layer seperti dropout.
6. Mentransformasi gambar target dan memastikan dimensinya sesuai model, terutama dimensi batch: gambar tunggal harus punya batch bernilai satu (misalnya dengan `unsqueeze`).
7. Memprediksi dengan forward pass.
8. Mengubah logit menjadi probabilitas dengan `torch.softmax`.
9. Mengubah probabilitas menjadi label dengan `torch.argmax`.
10. Memplot gambar dengan Matplotlib, dengan judul berisi label prediksi (dari langkah 9) dan probabilitas prediksi (dari langkah 8).

Cobalah menulis fungsi ini sendiri, dengan acuan fungsi serupa di bab Custom Datasets, lalu menguji model pada beberapa gambar acak dari data uji. Kita kerjakan di sub-bab berikutnya.

## Ringkasan

- Data prediksi harus sama dalam bentuk, tipe data, device, dan transformasi dengan data latih.
- Gunakan `model.eval()` dan `torch.inference_mode()` saat memprediksi.
- Fungsi prediksi: buka gambar, transformasi, prediksi, softmax, argmax, lalu plot dengan judul prediksi dan probabilitas.
