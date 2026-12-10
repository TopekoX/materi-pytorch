# Apa itu Going Modular

## Learning objectives

- Memahami arti *going modular*: mengubah kode notebook yang berguna menjadi skrip Python yang bisa dipakai ulang.
- Mengetahui struktur direktori yang menjadi tujuan bab ini.
- Mengenal gambaran menjalankan training dari command line.

## Mendapatkan bantuan

Cara mencari bantuan sama seperti bab-bab sebelumnya:

1. Ikuti kodenya: tulis dan jalankan sendiri. Semua sumber kode ada di repositori GitHub materi.
2. Coba sendiri dan lihat hasilnya. Tekan `Shift + Cmd/Ctrl + Space` untuk membaca docstring.
3. Jika masih buntu, cari di internet (StackOverflow atau dokumentasi PyTorch).
4. Ulangi, dan ingat motto: *ikuti kodenya, jalankan kodenya*.
5. Terakhir, tanyakan di halaman diskusi GitHub repositori materi dengan membuat diskusi baru. Pilih kategori Q&A, sebutkan bab dan nomor materinya.

## Apa itu going modular?

Kamu mungkin sudah menulis banyak kode bagus di notebook dan bertanya-tanya: bisakah dipakai lagi di tempat lain? Di bab-bab sebelumnya kita sengaja menulis training loop dan pemuatan data
berkali-kali, karena cara terbaik berlatih kode adalah dengan menulis lebih banyak kode. Sekarang, setelah cukup berlatih, kita ingin **memakai ulang** kode itu.

Inti bab ini: **memindahkan kode paling berguna dari notebook ke skrip Python** (file `.py`).

Pada bab sebelumnya kita membuat *Food Vision Mini*: memuat data gambar pizza, steak, dan sushi, membangun dan melatih model, lalu membuat prediksi. Sekarang fokusnya mengubah kode untuk
memuat data, membangun model, dan melatih model menjadi serangkaian skrip Python.

## Struktur yang dituju

![Struktur direktori going_modular](../assets/images/going-modular-structure.svg)

Struktur ini bisa disesuaikan dengan masalah yang kamu kerjakan, tetapi pola seperti ini sering ditemui pada kode PyTorch di dunia nyata.

## Melatih model dengan satu baris

Tujuan akhirnya: melatih model PyTorch dengan satu perintah di command line, sambil menentukan hyperparameter seperti model, ukuran batch, learning rate, dan jumlah epoch.

```bash
python train.py --model tinyvgg --batch_size 32 --lr 0.001 --num_epochs 10
```

![Argument flag pada perintah train.py](../assets/images/command-line-train.svg)

Perintah ini berarti: latih model TinyVGG dengan batch size 32 dan learning rate 0,001 selama 10 epoch. Bagian `--model`, `--batch_size`, dan seterusnya disebut **argument flag**
(dibahas nanti). Hyperparameter lain, misalnya jumlah hidden unit, bisa ditambahkan dengan cara yang sama.

Pola ini lazim di kode PyTorch sungguhan: pustaka seperti Detectron2 (visi komputer dari Meta) menjalankan `train` lewat skrip Python dengan berkas konfigurasi, dan repositori
`torchvision` (folder `references`) menyimpan skrip seperti `train.py`, `utils.py`, dan `engine.py` untuk deteksi objek. Tim PyTorch juga melatih model visi komputer terbaru dengan skrip
`train.py` (dijalankan dengan `torchrun`) yang menerima banyak hyperparameter seperti ukuran batch dan learning rate scheduler. Detailnya di luar cakupan bab ini, tetapi prinsipnya sama.

## Alur kerja dari notebook ke skrip

Ini hanya salah satu dari banyak cara:

1. Mulai di Jupyter atau Google Colab, karena sangat cocok untuk bereksperimen dan memvisualisasikan.
2. Setelah ada kode sel yang berguna, pindahkan ke skrip Python. Contoh `data_setup.py`: berisi impor (`os`, `datasets`, `transforms`, `DataLoader`) dan fungsi yang mengembalikan
   data loader latih, data loader uji, dan nama kelas.

Bab ini terdiri dari dua notebook:

- **Cell mode** (bagian 1): notebook biasa yang dijalankan dari atas ke bawah, hanya menjalankan kode Python di sel.
- **Script mode** (bagian 2): mengubah kode berguna dari cell mode menjadi skrip Python dengan **magic command** Jupyter. Magic command diawali `%%`, misalnya `%%writefile going_modular/model_builder.py`
  yang menulis isi sel ke file `model_builder.py`.

Setiap bagian alur kerja (menyiapkan data, membangun model, training, evaluasi, menyimpan) bisa dijadikan skrip tersendiri.

## Cakupan bab

- Mentransformasi data untuk model.
- Memuat data kustom dengan fungsi bawaan.
- Membangun Food Vision Mini untuk mengklasifikasi gambar pizza, steak, dan sushi.
- **Inti bab:** mengubah kode notebook yang berguna menjadi skrip Python.
- Melatih model dari command line.

## Ringkasan

- *Going modular* = memindahkan kode notebook yang berguna ke skrip `.py` agar bisa dipakai ulang.
- Tujuan akhir: struktur `data_setup.py`, `engine.py`, `model_builder.py`, `train.py`, `utils.py`, dan melatih model lewat satu perintah.
- Dua notebook: cell mode (notebook biasa) dan script mode (membuat skrip dengan `%%writefile`).
