# Apa itu PyTorch

## Learning objectives

- Mengetahui apa itu PyTorch dan kenapa dipakai.
- Memahami peran GPU, CUDA, dan TPU.

!!! tip "Sumber utama"
    Situs resmi PyTorch (pytorch.org) adalah rujukan utama: ekosistem, cara instalasi di komputer lokal,
    dokumentasi, GitHub, blog, dan contoh-contoh. Materi ini tidak menggantikan isi situs tersebut.
    Sering-seringlah membukanya saat menulis kode PyTorch.

## Apa itu PyTorch?

- *Framework* deep learning untuk riset yang paling populer.
- Memungkinkan kita menulis kode deep learning yang cepat di Python, dengan akselerasi GPU.
- Memberi akses ke banyak model deep learning yang sudah dibuat sebelumnya lewat **Torch Hub**
  (juga `torchvision.models`). Ini berguna untuk *transfer learning*.
- Menyediakan ekosistem untuk seluruh alur machine learning:
  1. **Pra-pemrosesan data**: memasukkan data (misalnya gambar) ke tensor, yaitu mewakilinya sebagai angka.
  2. **Membangun model**, misalnya neural network, untuk memodelkan data itu.
  3. **Men-deploy model** ke aplikasi atau cloud.
- Awalnya dirancang dan dipakai internal oleh Facebook (sekarang Meta), kini *open source* dan dipakai
  perusahaan seperti Tesla, Microsoft, dan OpenAI.

## Kenapa PyTorch?

### Favorit para peneliti

Situs *Papers with Code* melacak paper machine learning terbaru dan apakah paper itu menyertakan kode.
Pada data yang ditunjukkan (Desember 2021), dari sekitar 65.000 paper yang dilacak,
**58%** diimplementasikan dengan PyTorch, jauh di atas framework lain seperti TensorFlow dan JAX
(PyTorch sendiri merupakan evolusi dari Torch yang ditulis dengan Python).
Angkanya bisa berbeda saat kamu membaca ini, jadi cek sendiri di situs tersebut.

Jika sebuah paper machine learning diterbitkan dan penelitiannya bagus, biasanya ada *repo*
(tempat menyimpan kode secara online) yang bisa kamu pakai untuk aplikasi atau risetmu.

### Perkakas yang makin mudah

François Chollet, pembuat Keras, menulis bahwa dengan perkakas seperti Colab, Keras, dan TensorFlow
(dan kini PyTorch), hampir siapa pun bisa menyelesaikan dalam sehari, tanpa investasi awal, masalah yang
di tahun 2014 membutuhkan tim engineer selama satu kuartal dan perangkat keras senilai 20.000 dolar.

### Dipakai di banyak tempat

- **Tesla**: Andrej Karpathy (Director of AI di Tesla) menjelaskan bahwa Tesla memakai PyTorch untuk
  model *computer vision* pada autopilot.
- **OpenAI**: salah satu lembaga riset AI terbesar, menyatakan standarisasi ke PyTorch pada Januari 2020.
- **Pertanian**: robot pertanian memakai PyTorch, misalnya *object detection* untuk menentukan gulma
  mana yang perlu disemprot.
- **Meta (Facebook)**: memakai PyTorch untuk seluruh aplikasi machine learning internalnya.
- **Microsoft**: sangat aktif di ekosistem PyTorch.
- Ada juga repo *The Incredible PyTorch* yang mengumpulkan banyak proyek yang dibangun di atas PyTorch.

### Menjalankan kode di GPU

Satu alasan lagi: PyTorch membantu menjalankan kode machine learning dengan **akselerasi GPU**.

- **GPU** (*graphics processing unit*) sangat cepat menghitung angka. Awalnya dirancang untuk
  video game, yang grafiknya butuh banyak perhitungan numerik.
- **CUDA** adalah platform komputasi paralel dan API yang memungkinkan perangkat lunak memakai
  GPU tertentu untuk komputasi umum. PyTorch memanfaatkan CUDA untuk menjalankan kode di GPU Nvidia.
- **TPU** (*tensor processing unit*) adalah chip yang lebih baru. PyTorch juga bisa berjalan di TPU,
  tetapi GPU jauh lebih umum dipakai, jadi materi ini berfokus pada GPU.

TPU disebut "tensor" karena machine learning dan deep learning banyak berurusan dengan **tensor**.

## Latihan

Sebelum lanjut: cari di Google atau mesin pencari lain, **apa itu tensor?** Catat apa yang kamu temukan.

## Ringkasan

- PyTorch: framework deep learning riset paling populer, kode Python dengan akselerasi GPU.
- Mencakup seluruh alur: data, model, sampai deployment.
- Dipakai Tesla, Meta, Microsoft, OpenAI, dan banyak peneliti.
- GPU (lewat CUDA) mempercepat komputasi. TPU juga ada, tapi GPU lebih umum.
