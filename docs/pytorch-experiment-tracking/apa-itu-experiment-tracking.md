# Apa itu Experiment Tracking

## Learning objectives

- Memahami apa itu experiment tracking dan kenapa dibutuhkan.
- Mengenal cara-cara melacak eksperimen di PyTorch.
- Mengetahui apa yang akan dibangun di bab ini.

Experiment tracking adalah topik penting dalam machine learning. Anggap bab ini **proyek besar pertama**: kita menggabungkan semua yang sudah dipelajari dan melacak beberapa eksperimen
untuk proyek Food Vision mini.

## Mendapat bantuan

Beberapa langkah jika menemui kesulitan:

1. Ikuti kodenya dan jalankan. Jika tidak yakin, lihat input dan outputnya.
2. Baca docstring fungsi (di Colab, tekan `Shift + Cmd/Ctrl + Space`).
3. Cari di internet: biasanya hasilnya StackOverflow atau dokumentasi PyTorch.
4. Coba lagi. Jika masih buntu, tanyakan di halaman diskusi materi.

Notebook yang dipakai di bab ini adalah notebook nomor tujuh, **PyTorch Experiment Tracking**, yang tersedia di GitHub materi dan juga dalam versi buku online yang bisa dicari.

## Apa itu experiment tracking?

Kita sudah membangun cukup banyak model. Kita mulai dari TinyVGG, yang hasilnya kurang baik. Lalu kita mencoba transfer learning di bab sebelumnya dan hasilnya baik.
Experiment tracking menjawab pertanyaan: **bagaimana tahu model mana yang paling baik?**

Tiga semboyan kerja yang dipakai sepanjang materi ini:

- Jika ragu, jalankan kodenya.
- *Experiment, experiment, experiment.*
- *Visualize, visualize, visualize.*

Bab ini menggali semboyan kedua: melacak eksperimen modeling pada Food Vision mini. Anggap dirimu seorang ilmuwan.

## Kenapa perlu dilacak?

Jika kita membangun banyak model, pelacakan bisa cepat kacau. Sejauh ini kita menyimpan hasil di dictionary: `results`, `model_1_results`, `model_2_results`, `model_1_v2_results`,
dan seterusnya. Itu baru sekitar 13 model, sedangkan pada proyek nyata jumlahnya jauh lebih banyak. Karena itu kita butuh cara yang **andal** untuk melacak dan menelusuri kembali.

Tujuan utamanya: **mencari tahu apa yang tidak berhasil supaya tahu apa yang berhasil**. Dengan begitu kita tahu apa yang dikurangi dan apa yang lebih banyak dicoba.

## Cara melacak eksperimen

| Cara | Keterangan |
| --- | --- |
| Dictionary Python, file CSV, atau `print` | Yang sudah kita pakai sejauh ini. |
| **TensorBoard** | Kita pakai di bab ini karena sudah terintegrasi dengan PyTorch. |
| Weights & Biases | Layanan pihak ketiga dengan antarmuka yang bagus: kurva loss, akurasi validasi, penggunaan CPU, dan lainnya. |
| MLflow | Library open source untuk seluruh alur kerja machine learning. |

Ada banyak alat pelacak eksperimen karena masalah ini besar. Sebagai bacaan tambahan, ada tulisan tentang experiment tracking dari situs *Made With ML*.
Fokus kita adalah TensorBoard, tetapi **prinsip-prinsipnya berlaku untuk layanan apa pun**.

## Yang akan dibangun

Kita melanjutkan Food Vision mini dengan experiment tracking. Setelah menjalankan beberapa eksperimen pemodelan, kita bisa melihat mana yang berhasil beserta kurva loss dan akurasinya.
Garis besar bab ini:

1. Persiapan: mengimpor kode dari bab sebelumnya.
2. Mengenal experiment tracking dengan PyTorch (`SummaryWriter` dan TensorBoard).
3. Membangun beberapa eksperimen model untuk Food Vision mini.
4. Mengevaluasi eksperimen dengan TensorBoard.
5. Membuat prediksi dengan model terbaik pada data kustom.

Machine learning itu sebagian seni, sebagian sains. Kita akan banyak menulis kode.

## Ringkasan

- Experiment tracking menjawab: model mana yang paling baik, dan apa yang perlu dicoba atau ditinggalkan.
- Dictionary, CSV, atau `print` cukup untuk beberapa model, tetapi cepat kacau saat eksperimen bertambah.
- TensorBoard terintegrasi dengan PyTorch; alternatifnya Weights & Biases dan MLflow.
- Prinsip pelacakannya sama di semua layanan.
