# Visualisasi Data

## Learning objectives

- Menulis fungsi `plot_predictions` dengan `matplotlib`.
- Membaca plot data latih, data uji, dan prediksi.
- Memahami apa yang menjadi tujuan model pada plot ini.

Data sebelumnya masih berupa angka-angka di layar. Agar lebih mudah dipahami, kita visualisasikan. Ingat
motto penjelajah data: *visualize, visualize, visualize*. Jika ada konsep yang belum dimengerti, melihat gambarnya
sering membantu.

## Fungsi `plot_predictions`

Fungsi ini menampilkan data latih, data uji, dan (jika ada) prediksi model. Nama dan parameter prediksinya
sudah disiapkan untuk dipakai nanti. Nilai awal `predictions` adalah `None` karena kita belum punya prediksi.

```python
def plot_predictions(train_data=X_train,
                     train_labels=y_train,
                     test_data=X_test,
                     test_labels=y_test,
                     predictions=None):
    """
    Plots training data, test data and compares predictions.
    """
    plt.figure(figsize=(10, 7))

    # Data latih dengan warna biru
    plt.scatter(train_data, train_labels, c="b", s=4, label="Training data")

    # Data uji dengan warna hijau
    plt.scatter(test_data, test_labels, c="g", s=4, label="Testing data")

    # Jika ada prediksi, gambar dengan warna merah
    if predictions is not None:
        plt.scatter(test_data, predictions, c="r", s=4, label="Predictions")

    # Tampilkan legenda
    plt.legend(prop={"size": 14})
```

Penjelasan singkatnya:

- `plt.figure(figsize=(10, 7))` membuat kanvas gambar.
- `plt.scatter` membuat scatter plot. Parameter `c` adalah warna (`"b"` biru, `"g"` hijau, `"r"` merah),
  `s` adalah ukuran titik, dan `label` dipakai untuk legenda. Untuk membaca dokumentasinya, tekan
  `Shift + Cmd + Space` atau cari "matplotlib scatter".
- Prediksi dibandingkan dengan `test_labels`, bukan dengan data latih. Model dilatih dengan data latih,
  lalu dievaluasi dengan meminta prediksi `y` dari `X_test` dan membandingkannya dengan `y_test` yang sebenarnya.

!!! note "Mengapa `is not None`, bukan `!= None`?"
    Baris `if predictions is not None:` memeriksa apakah prediksi diberikan. Jika tidak, `predictions`
    bernilai `None` dan bagian plot prediksi dilewati.

    - **`is not None`** membandingkan **identitas**: apakah objeknya benar-benar objek `None`. `None` hanya ada
      satu di seluruh program, sehingga pemeriksaan ini selalu tepat.
    - **`!= None`** membandingkan **nilai** lewat method `__ne__` milik objek yang diperiksa. Pada array NumPy,
      `arr != None` bisa menghasilkan array boolean per elemen, dan `if` pada array itu menimbulkan error
      *"The truth value of an array with more than one element is ambiguous"*. Tensor PyTorch dan array NumPy
      sama-sama punya perilaku perbandingan per elemen, jadi jangan mengandalkan `!=` untuk keduanya.

    Karena `predictions` nanti berupa tensor, `is not None` adalah pilihan yang aman. Gaya ini juga dianjurkan
    PEP 8. Jangan menggantinya dengan `if predictions:`, sebab pada tensor banyak elemen itu juga memicu
    error "ambigu". Aturannya: untuk memeriksa `None`, pakai `is None` atau `is not None`. Untuk
    membandingkan angka atau string, pakai `==` dan `!=`.

Jalankan fungsinya. Karena semua argumen sudah punya nilai bawaan, tidak ada yang perlu dimasukkan:

```python
plot_predictions();
```

![Plot data latih dan data uji](../assets/images/plot-data.svg)

Hasilnya berupa titik-titik pada garis lurus: biru untuk data latih dan hijau untuk data uji. Tidak ada titik merah karena belum ada prediksi.

![Plot data latih (biru) dan data uji (hijau) yang membentuk satu garis lurus](../assets/images/plot-data-latih-uji.png)

## Membaca plotnya

Dataset ini sesederhana mungkin: satu garis lurus. Kita sebenarnya tidak perlu machine learning untuk
masalah ini, tetapi machine learning menyenangkan untuk dicoba.

Tugas model:

- **Titik biru** adalah input. Model mencari pola di titik-titik ini, yaitu hubungan antara nilai `X` dan
  nilai `y`.
- **Titik hijau** adalah output ideal. Jika model diberi `X_test`, ia seharusnya memprediksi `y_test`.
- **Titik merah** (nanti) adalah prediksi model. Model yang sempurna menghasilkan titik merah yang tepat menimpa titik hijau.

Hubungan `X` dan `y` di sini kita ketahui karena kita sendiri yang membuatnya: `y = weight * X + bias`.
Dalam rumus sekolah, ini gradien ditambah intercept.

## Ringkasan

- Visualisasi membantu memahami data: biru untuk data latih, hijau untuk data uji, merah untuk prediksi.
- `plot_predictions` dibuat sekali dan dipakai ulang sepanjang bab.
- Model ideal menghasilkan titik merah yang menimpa titik hijau.
