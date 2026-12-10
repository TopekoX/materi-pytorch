# Plot Prediksi

## Learning objectives

- Memplot sampel gambar beserta label prediksi dan label sebenarnya.
- Memberi warna judul sesuai benar atau salahnya prediksi.
- Menemukan pola kesalahan model dan kemungkinan label yang membingungkan.

Kita punya kelas prediksi dan label asli. Karena yang diprediksi adalah gambar, kita plot gambarnya bersama prediksinya, mengikuti motto
*visualize, visualize, visualize*.

## Kodenya

```python
plt.figure(figsize=(9, 9))
nrows = 3
ncols = 3
for i, sample in enumerate(test_samples):
    # Buat subplot
    plt.subplot(nrows, ncols, i + 1)

    # Plot gambar target
    plt.imshow(sample.squeeze(), cmap="gray")

    # Label prediksi dalam bentuk teks
    pred_label = class_names[pred_classes[i]]

    # Label sebenarnya dalam bentuk teks
    truth_label = class_names[test_labels[i]]

    # Judul plot
    title_text = f"Pred: {pred_label} | Truth: {truth_label}"

    # Ubah warna judul: hijau jika benar, merah jika salah
    if pred_label == truth_label:
        plt.title(title_text, fontsize=10, c="g")
    else:
        plt.title(title_text, fontsize=10, c="r")

    plt.axis(False);
```

- Grafik 3 × 3 cocok untuk sembilan sampel. Jumlahnya bebas diubah.
- `i + 1` dipakai sebagai indeks subplot karena indeks tidak boleh dimulai dari nol.
- `squeeze()` menghapus dimensi kanal agar bisa diplot.
- Label teks didapat dengan mengindeks `class_names` memakai label angka, supaya mudah dibaca manusia.
- Judul berwarna **hijau** untuk prediksi benar dan **merah** untuk yang salah. Sebagai tambahan, kamu juga bisa menampilkan probabilitas prediksi
  di judul.
- `plt.axis(False)` mematikan sumbu agar ruang gambar lebih luas.

## Mengamati hasil

Pada sampel acak bawaan seed 42, semua prediksi benar (misalnya sandal dan celana panjang), yang cukup bagus. Ulangi dengan sampel acak lain
(hapus seed lalu ambil sembilan sampel baru) dan jalankan sel prediksi dan plotnya lagi. Terkadang semua benar; terkadang ada yang salah.

Contoh kesalahan yang ditemukan:

- Prediksi *dress* padahal sebenarnya *coat*. Gambarnya memang bisa terlihat seperti gaun.
- Prediksi *dress* padahal sebenarnya *shirt* (agak panjang untuk kemeja, tetapi masih masuk akal).
- Prediksi *pullover* padahal sebenarnya *coat*.
- Prediksi *T-shirt/top* padahal sebenarnya *shirt*.

Kesalahan yang menarik adalah yang paling informatif. Pada dataset besar mana pun, bisa ada label yang salah (sekadar karena hukum bilangan besar).
Itu alasan membandingkan prediksi dan label asli pada banyak sampel acak: mengetahui apakah hasil model sebenarnya lebih baik atau lebih buruk
dari yang tampak pada angka akurasi. Label yang tumpang tindih, misalnya *T-shirt/top* dan *shirt*, bisa membingungkan manusia juga. Model bisa
memberi tahu kita sesuatu tentang data kita.

Sub-bab berikutnya memeriksa kebingungan ini lewat **confusion matrix**.

## Ringkasan

- Plot gambar sampel bersama label prediksi dan label asli (judul hijau jika benar, merah jika salah).
- Lihat banyak sampel acak, terutama kesalahan, untuk memahami perilaku model.
- Kesalahan model bisa mengungkap label yang ambigu atau salah pada dataset.
