# Eksperimen di TensorBoard

## Learning objectives

- Menampilkan semua eksperimen sekaligus di TensorBoard.
- Membandingkan model berdasarkan akurasi uji dan loss uji.
- Memahami trade-off antara performa dan kecepatan.
- Mengenal TensorBoard.dev.

Kita sudah mengikuti semboyan *experiment, experiment, experiment*. Sekarang *visualize, visualize, visualize*.

## Menampilkan di notebook

```python
%load_ext tensorboard
%tensorboard --logdir runs
```

Jika ekstensi sudah dimuat, perintah ini hanya mengingatkan bahwa ia sudah ada. Kamu juga bisa menjalankan TensorBoard di VS Code (cari panduannya).
Semua eksperimen langsung termuat otomatis.

Tips tampilan:

- Fokus ke data uji dengan menyaring `test`.
- Matikan smoothing (atau biarkan sekitar 0,5) untuk melihat nilai mentah.
- Sembunyikan run lain yang bukan hari ini; kita hanya butuh run berawalan tanggal eksperimen kita.
- Kolom nilai di bagian bawah grafik menunjukkan nilai akhir dan lama eksperimen.
- Kotak pencarian mendukung **regex**, jadi bisa menyaring eksperimen dengan 10 epoch atau data 20% saja.

## Membaca hasilnya

Pada percobaan sumber:

- **Akurasi uji tertinggi**: EfficientNet_B2 dengan data 20% dan 10 epoch, dengan akurasi uji sedikit di bawah 95%. Eksperimen ini berjalan sekitar satu menit.
- Model lain tidak jauh tertinggal. Misalnya, ada model yang dilatih setengah lamanya dan hanya sedikit lebih rendah (sekitar satu poin persentase). Inilah **trade-off antara performa dan kecepatan**,
  alasan kita membandingkan ukuran model, jumlah data, dan waktu training.
- **Loss uji terendah**: EfficientNet_B0 dengan 10 epoch, dengan selisih kecil dari peringkat kedua, yaitu EfficientNet_B2 dengan data 20% dan 10 epoch.

Tren umumnya: **model yang lebih besar, data lebih banyak, dan training lebih lama cenderung memberi hasil lebih baik.** Kata "cenderung" penting, karena tidak selalu begitu. Hal ini sesuai dengan
yang sudah dibahas: makin besar model, makin banyak data, dan makin lama dilatih (sampai titik tertentu), makin baik hasilnya.

Dari dua metrik itu, kita memilih **EfficientNet_B2, data 20%, 10 epoch** sebagai model terbaik. Ia punya akurasi uji tertinggi dan loss uji terendah kedua, sehingga trade-off-nya lebih baik
daripada memilih loss terendah dengan akurasi sedikit lebih rendah.

!!! note "Angka bisa berbeda"
    Karena keacakan dalam deep learning, angkamu bisa sedikit berbeda dari di sini. Perhatikan **tren** hasil, bukan angka persisnya.

## Ide eksperimen berikutnya

Karena model terbaik adalah yang paling "besar" di semua tombol, eksperimen selanjutnya bisa menaikkan lagi: model yang lebih besar (misalnya B4), data 40% atau 50%, atau 50 epoch alih-alih 10.

## TensorBoard.dev

Untuk berbagi hasil eksperimen ke teman atau kolega, TensorBoard punya layanan unggah (TensorBoard.dev), dijalankan dari notebook:

```python
!tensorboard dev upload --logdir runs \
    --name "07. PyTorch Experiment Tracking: FoodVision Mini model results" \
    --description "Comparing results of different model size, training data amount and training time."
```

Perintah ini meminta kode otorisasi (buka tautan, masuk, lalu tempelkan kode) dan mengunggah semua scalar di folder `runs`, lalu memberi tautan publik.

!!! warning "Hasil yang diunggah bersifat publik"
    Jangan mengunggah data sensitif. Kode otorisasi sebaiknya tidak ditampilkan di notebook yang dibagikan.

!!! info "Status layanan"
    Layanan TensorBoard.dev sudah dihentikan, sehingga perintah di atas mungkin tidak lagi berfungsi. Alternatif untuk melacak dan berbagi eksperimen antara lain Weights & Biases dan MLflow.

## Ringkasan

- `%tensorboard --logdir runs` menampilkan semua eksperimen; saring dengan pencarian (regex didukung).
- Bandingkan akurasi uji dan loss uji; pertimbangkan trade-off performa dan waktu training.
- Tren: model lebih besar, data lebih banyak, dan training lebih lama cenderung lebih baik.
- Model terpilih: EfficientNet_B2, data 20%, 10 epoch.
