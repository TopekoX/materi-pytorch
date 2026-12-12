# Hasil di TensorBoard

## Learning objectives

- Menampilkan TensorBoard di dalam notebook.
- Membaca grafik loss dan akurasi serta mengenali tanda overfitting.
- Melihat graf model dan mengenal cara lain melihat TensorBoard.

## Cara melihat TensorBoard

Ada beberapa cara melihat hasil: langsung di notebook (yang kita pakai), lewat VS Code, atau mengunggah ke TensorBoard.dev (lihat sub-bab "Eksperimen di TensorBoard").
Karena memakai Colab, kita pakai cara di notebook.

```python
%load_ext tensorboard
%tensorboard --logdir runs
```

- `%load_ext tensorboard` memuat ekstensi TensorBoard. TensorBoard sudah terpasang di Colab; jika menjalankan lokal, pasang dengan `pip install tensorboard`.
- `--logdir runs` menunjuk folder log, yaitu folder bawaan `SummaryWriter`.

Tunggu sebentar sampai TensorBoard muncul. Ada tombol refresh untuk memperbarui tampilan, jadi saat training lama kita bisa memantaunya secara langsung.

## Tab Scalars

Di tab **Scalars** muncul grafik yang kita lacak lewat `add_scalars`. Tips:

- Atur **smoothing** ke 0 untuk melihat nilai mentah (smoothing membuat garis lebih halus dengan merata-ratakan).
- Gunakan kotak pencarian dan centang di sisi kiri untuk menampilkan atau menyembunyikan run tertentu, misalnya hanya nilai uji (`test`).
- Tahan `Alt` sambil scroll untuk zoom.
- Di bagian bawah ada informasi seperti jumlah step, waktu, dan waktu relatif.

Pada contoh ini, loss dan akurasi bergerak ke arah yang benar. Namun, loss uji tampak naik di dekat akhir, yang bisa menjadi petunjuk **overfitting** (loss latih lebih rendah daripada loss uji).
Ada beberapa cara menangani overfitting, silakan dieksplorasi sendiri.

## Tab Graphs

Berkat `add_graph`, tab **Graphs** menampilkan model kita: gambar masukan berukuran 32 × 3 × 224 × 224, lalu blok EfficientNet (`features`, `avgpool`, `classifier`), dan bisa dibuka lebih dalam sampai layer
`Conv2d`, `BatchNorm2d`, dan aktivasi `SiLU`. Pada classifier terlihat layer dropout dan layer linear dengan bobot dan bias. Klik tiap node untuk melihat detailnya.

Ini memperlihatkan bahwa TensorBoard bukan hanya untuk melihat hasil training, tetapi juga **arsitektur model**. Ingin tahu satu layer? Cari dokumentasinya, misalnya `torch.nn.BatchNorm2d`.
Semangatnya sama: bereksperimen, tidak hanya dengan melatih model berbeda, tetapi juga dengan memeriksa model.

## Yang bisa dilacak lagi

Selain scalar, `SummaryWriter` bisa melacak gambar (`add_image`, `add_images`), video, audio, dan teks. Lihat dokumentasi untuk eksplorasi lebih jauh.

Sejauh ini kita hanya melihat satu model. Untuk banyak eksperimen, fungsi `train` perlu menerima writer sebagai parameter (sub-bab berikutnya).

## Ringkasan

- `%load_ext tensorboard` dan `%tensorboard --logdir runs` menampilkan TensorBoard di notebook.
- Tab Scalars menunjukkan loss dan akurasi; tab Graphs menunjukkan arsitektur model.
- Loss uji yang naik saat loss latih turun adalah tanda overfitting.
