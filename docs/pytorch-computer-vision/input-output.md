# Input dan Output

## Learning objectives

- Memahami bagaimana gambar direpresentasikan sebagai tensor.
- Membedakan color channels first (NCHW) dan color channels last (NHWC).
- Menentukan bentuk output sesuai jumlah kelas.
- Mengetahui garis besar alur kerja computer vision dengan PyTorch.

![Alur data pada masalah computer vision](../assets/images/cv-input-output.svg)

## Contoh multiclass: foto makanan

Bayangkan kita ingin mengenali foto makanan. Kita mulai dengan banyak gambar yang punya tinggi dan lebar tertentu,
misalnya 24 × 24, dan **tiga kanal warna**. Tiga karena setiap piksel punya nilai untuk **merah, hijau, dan biru**
(RGB). Piksel yang agak oranye, misalnya, punya nilai merah lebih tinggi dan biru serta hijau lebih rendah.

Seperti semua data di machine learning, gambar harus **diwakili dengan angka**. Format yang lazim adalah tensor dengan
nilai untuk tinggi, lebar, dan kanal warna. Tensor ini menjadi input algoritma machine learning. Untuk banyak masalah
computer vision populer, algoritmanya sudah tersedia; kalau belum, kita bisa membangunnya.

Outputnya dibentuk sesuai masalah. Pada contoh ini ada **tiga output**, satu per kelas: probabilitas prediksi untuk sushi,
steak, dan pizza. Model bisa salah, yaitu ketika nilai tertinggi jatuh pada kelas yang keliru. Itu wajar karena machine
learning bersifat probabilistik. Untuk memperbaikinya, kita tunjukkan lebih banyak gambar sushi, steak, dan pizza agar model
membangun representasi internal yang lebih baik, sehingga hasilnya lebih baik untuk gambar yang belum pernah dilihat.

Jumlah kelas bisa diubah sesuai masalahmu: 5, 100, atau 1000. Jika 100 kelas, bentuk output-nya 100. Hasil prediksi
ini bisa dipakai untuk memperkaya aplikasi, misalnya menampilkan informasi tentang makanan yang terdeteksi.

Polanya sama pada semua masalah computer vision:

1. **Representasikan data dengan angka.**
2. **Pilih model** yang mampu mencocokkan data dengan cara yang kita inginkan. Untuk klasifikasi gambar, modelnya
   biasanya **CNN**. Untuk deteksi objek atau segmentasi, modelnya berbeda.
3. **Bentuk output** agar sesuai dengan masalah.

CNN biasanya paling baik untuk data gambar. Penelitian terbaru juga menunjukkan arsitektur **transformer** bekerja baik
untuk gambar, tetapi di sini kita fokus pada CNN.

## Bentuk input dan output

Salah satu masalah utama di machine learning adalah memastikan bentuk tensor input dan output saling cocok. Untuk gambar
steak tadi, dimensinya bisa berupa **batch size, tinggi, lebar, kanal warna**.

- **Batch size**: bisa diatur sesuka kita, misalnya 32. Ini umum, tetapi bisa diubah (64, 512, dan seterusnya)
  tergantung perangkat keras dan model. Pada slide sumber ditulis `None` karena nilainya fleksibel.
- **Tinggi dan lebar**: bisa diubah juga, misalnya 512 × 512. Makin besar, makin banyak angka yang mewakili gambar,
  sehingga komputasinya makin berat. **224 × 224** adalah titik awal yang umum.
- **Kanal warna**: 3 untuk gambar berwarna.
- **Output**: sesuai jumlah kelas (3 pada contoh ini).

Contoh lain adalah gambar **grayscale** (hitam-putih, 1 kanal) berukuran kecil, 28 × 28, untuk barang busana. Polanya
sama: representasikan dengan angka, lewatkan ke model, lalu model mengeluarkan jenis pakaian, misalnya kaus. Pada bab ini
kita akan memakai dataset dengan **sepuluh jenis pakaian**, gambarnya berupa grayscale sehingga detailnya sedikit, dan
modelnya diharapkan mengenali apakah itu sepatu bot, kemeja, celana, gaun, dan seterusnya.

## Color channels first atau last

Dua cara menyusun dimensi:

| Urutan | Bentuk | Nama |
| --- | --- | --- |
| Color channels **last** | `[batch, tinggi, lebar, kanal]` | NHWC |
| Color channels **first** | `[batch, kanal, tinggi, lebar]` | NCHW |

Mengapa dua bentuk? Karena kamu akan bertemu banyak representasi data, terutama gambar. Banyak pustaka memakai
color channels last, tetapi **PyTorch saat ini bawaannya color channels first**. (Ini bisa berubah di masa depan.)
Penting dicatat: jika urutan dimensinya salah, akan muncul error. Ada cara untuk berpindah di antara keduanya, dan
datanya sama saja, hanya urutannya yang berbeda. Ada perdebatan format mana yang terbaik, dan sepertinya color channels
last akan menang dalam jangka panjang karena lebih efisien, tetapi itu di luar cakupan di sini. Bentuk-bentuk ini akan
berbeda tergantung masalah yang dikerjakan.

## Alur kerja dengan PyTorch

Kita mengikuti alur kerja PyTorch yang sudah dikenal:

1. **Siapkan data** dan ubah menjadi tensor, dengan `torchvision.transforms`. Muat dengan `torch.utils.data.Dataset`
   dan `torch.utils.data.DataLoader`.
2. **Bangun model** atau pilih model terlatih (*pretrained*) dengan `torch.nn` dan `torchvision.models`.
3. Pilih **loss function** dan **optimizer** (`torch.optim`).
4. **Latih** model.
5. **Evaluasi** dengan `torchmetrics` atau fungsi metrik buatan sendiri.
6. **Perbaiki** lewat eksperimen. Kita sudah pernah mencobanya dengan berbagai model dan hyperparameter.
7. **Simpan dan muat** model terlatih untuk dipakai di tempat lain.

Ini baru gambaran umum dari yang akan kita kode. Pertanyaan berikutnya: apa itu CNN?

## Ringkasan

- Gambar diwakili tensor: batch, kanal warna, tinggi, dan lebar. Bawaan PyTorch: color channels first (NCHW).
- Bentuk output sama dengan jumlah kelas.
- Pola umum: representasikan data dengan angka, pilih model (biasanya CNN), bentuk output sesuai masalah.
- Urutan dimensi yang salah menyebabkan error; datanya sama, hanya urutannya berbeda.
