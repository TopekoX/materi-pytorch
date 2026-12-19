# Apa itu Computer Vision

## Learning objectives

- Memahami apa itu masalah computer vision.
- Mengenal contoh-contohnya: klasifikasi, deteksi objek, dan segmentasi.
- Mengetahui garis besar isi bab ini.

Bab ini membahas **computer vision** dan **convolutional neural network** (CNN) dengan PyTorch. Computer vision adalah
salah satu topik deep learning yang paling menarik.

!!! tip "Kalau menemui kesulitan"
    Caranya sama seperti bab-bab sebelumnya:

    1. Ikuti kodenya sebisa mungkin dan ketik sendiri. Jika ragu, jalankan kodenya dan lihat input serta outputnya.
    2. Baca *docstring* fungsi yang dipakai (`Shift + Cmd + Space` di Mac atau `Shift + Ctrl + Space` di Windows pada
       Google Colab).
    3. Cari kode atau pesan error di internet (misalnya Stack Overflow) dan dokumentasi PyTorch.
    4. Coba lagi.
    5. Jika masih buntu, bertanyalah di tab *Discussions* repositori materi. Tulis nomor bab, masalahmu, dan kodenya
       dengan format kode (di antara tanda *backtick*) agar mudah dibaca, lalu pilih kategori yang sesuai, misalnya Q&amp;A.

    Seluruh kode bab ini juga ada pada notebook "PyTorch Computer Vision" di repositori materi dan versi bukunya.
    Jika macet, bandingkan dengan notebook itu.

## Apa itu masalah computer vision?

Secara sederhana: jika kamu bisa **melihatnya**, kemungkinan besar itu bisa dirumuskan sebagai masalah computer vision.
Cakupannya luas. Beberapa contoh konkret:

| Jenis | Contoh | Keterangan |
| --- | --- | --- |
| **Klasifikasi biner** | Foto ini steak atau pizza? | Model menerima piksel gambar dan mempelajari pola yang membentuk steak, juga pola pizza. Kita **tidak** memberi tahu apa yang harus dipelajari; model menemukannya sendiri dari contoh |
| **Klasifikasi multiclass** | Foto ini sushi, steak, atau pizza? | Kelasnya bisa tiga, seratus, atau lebih. Aplikasi pengenal makanan dari foto bekerja seperti ini: pertama mengenali apakah gambar berisi makanan, lalu makanan apa |
| **Deteksi objek** | Di mana letak mobil tertentu pada rekaman kamera? | Pertanyaannya: *di mana* benda yang dicari berada dalam gambar |
| **Segmentasi** | Bagian mana dari foto yang langit, kulit, rambut, atau latar belakang? | Gambar dibagi menjadi beberapa bagian lalu tiap bagian diolah dengan cara berbeda. Itu dipakai dalam *computational photography* di ponsel untuk memperbaiki langit, warna kulit, atau menghapus latar |

### Klasifikasi biner

![Foto pizza dan steak masuk ke model, lalu model memilih steak atau pizza](../assets/images/cv-klasifikasi-biner.svg)

### Klasifikasi multiclass

![Foto sushi masuk ke model, lalu model memilih sushi dari kelas sushi, steak, dan pizza](../assets/images/cv-klasifikasi-multiclass.svg)

### Deteksi objek

![Gambar jalan dengan kotak penanda di sekitar mobil yang dicari](../assets/images/cv-deteksi-objek.svg)

### Segmentasi

![Foto orang dibagi menjadi bagian langit, rambut, kulit, dan pakaian](../assets/images/cv-segmentasi.svg)

### Mobil swakemudi

Contoh lain adalah mobil swakemudi. Mobil Tesla memakai delapan kamera untuk perangkat lunak *full self-driving*. Gambar
dari kamera-kamera itu dilewatkan ke jaringan saraf dan diubah menjadi representasi lingkungan di sekitar mobil dalam
bentuk **vektor**, yaitu deretan angka panjang. Alasannya, komputer memahami angka jauh lebih baik daripada gambar.
Hasil persepsi itu lalu dipakai untuk merencanakan ke mana mobil harus bergerak (misalnya berhenti di rambu stop).
Tesla menggunakan PyTorch untuk melatih model-modelnya, dengan kode yang mirip dengan yang kita tulis, tentu disesuaikan
dengan masalah mereka. Banyak perusahaan juga membagikan riset machine learning mereka di situs masing-masing.

![Delapan kamera mobil, jaringan saraf, vektor, lalu perencanaan gerak](../assets/images/cv-swakemudi.svg)

Untuk melihat ragam kegunaan computer vision, cari "apa saja aplikasi computer vision" di internet.

## Yang dibahas di bab ini

- Mengambil dataset computer vision memakai **`torchvision`**. PyTorch punya beberapa pustaka domain, dan `torchvision`
  khusus untuk masalah penglihatan, termasuk dataset siap pakai untuk bermain-main.
- Arsitektur **convolutional neural network** (CNN) dengan PyTorch.
- Masalah klasifikasi gambar multiclass dari awal sampai akhir.
- Langkah pemodelan dengan CNN: membuat CNN, memilih loss function dan optimizer, melatih model, lalu mengevaluasinya.

Pendekatannya masih "memasak" kode bersama-sama: sebagian seni, sebagian ilmu. Sub-bab berikutnya membahas input dan output
masalah computer vision.

## Ringkasan

- Hampir semua yang bisa dilihat dapat dirumuskan sebagai masalah computer vision.
- Contoh: klasifikasi biner dan multiclass, deteksi objek, segmentasi, serta persepsi pada mobil swakemudi.
- Model menemukan sendiri pola dari contoh gambar, tidak diberi tahu apa yang harus dipelajari.
- Bab ini memakai `torchvision`, CNN, dan klasifikasi gambar multiclass.
