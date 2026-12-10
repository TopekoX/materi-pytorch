# Alur Kerja PyTorch

## Learning objectives

- Mengenal enam langkah alur kerja PyTorch dari data sampai model tersimpan.
- Menyiapkan notebook baru untuk bab ini.
- Mengenal `torch.nn` sebagai kumpulan blok bangunan neural network.

Setelah paham tensor, pertanyaan berikutnya: apa yang dilakukan dengan tensor itu? Bab ini menjawabnya lewat satu
contoh lengkap dari awal sampai akhir. Garis besarnya:

| Langkah | Isi |
| --- | --- |
| 1. Data | Menyiapkan data dan mengubahnya menjadi tensor |
| 2. Model | Membangun model, atau memakai model yang sudah dilatih |
| 3. Training | Memilih *loss function* dan *optimizer*, lalu menulis training loop agar model belajar dari data |
| 4. Prediksi | Membuat prediksi dan mengevaluasi model (*inference*) |
| 5. Simpan | Menyimpan dan memuat kembali model terlatih |
| 6. Gabungkan | Menyatukan semua langkah di atas |

![Alur kerja PyTorch](../assets/images/pytorch-workflow.svg)

Ada satu langkah lagi, yaitu memperbaiki model lewat eksperimen. Langkah itu hanya disinggung, karena baru
dibahas mendalam di bab-bab berikutnya.

!!! note "Banyak jalan menuju Roma"
    Di deep learning, satu hal sering punya beberapa cara. Alur ini hanya garis besar yang kasar,
    bukan satu-satunya cara.

## Kalau menemui kesulitan

1. **Ikuti dan ketik kodenya sendiri.** Pegangan utamanya: *jika ragu, jalankan kodenya*. Coba, salah, coba lagi
   sampai benar.
2. **Baca *docstring*.** Di Colab, tekan `Shift + Cmd + Space` (Mac) atau `Shift + Ctrl + Space` (Windows)
   di dalam tanda kurung fungsi untuk melihat dokumentasinya.
3. **Cari di internet.** Biasanya kamu akan sampai ke StackOverflow atau dokumentasi PyTorch. Dokumentasi
   adalah sumber kebenaran untuk semua hal tentang PyTorch.
4. **Bertanya.** Tempat terbaik adalah tab *Discussions* di repositori GitHub materi ini. Sertakan kode yang
   sedang kamu jalankan supaya mudah dilacak.

## Menyiapkan notebook

Buat notebook baru di Colab, lalu beri judul, misalnya `00_pytorch_workflow`. Di sel markdown pertama, tulis tautan
ke sumber rujukan dan tempat bertanya. Dari sini, kodenya ditulis bersama dan penjelasannya menyusul saat dibutuhkan.

Daftar langkah di atas bisa dicatat sebagai dictionary agar mudah dilihat lagi:

```python
what_were_covering = {
    1: "data (prepare and load)",
    2: "build model",
    3: "fitting the model to data (training)",
    4: "making predictions and evaluating a model (inference)",
    5: "saving and loading a model",
    6: "putting it all together",
}
what_were_covering
```

```text title="Output"
{1: 'data (prepare and load)',
 2: 'build model',
 3: 'fitting the model to data (training)',
 4: 'making predictions and evaluating a model (inference)',
 5: 'saving and loading a model',
 6: 'putting it all together'}
```

Lalu impor yang dibutuhkan:

```python
import torch
from torch import nn  # berisi semua blok bangunan untuk neural network
import matplotlib.pyplot as plt

torch.__version__
```

Versi torch yang tampil bergantung pada lingkungan kamu. Jika versimu lebih baru dari yang dipakai di sini,
kodenya tetap bisa dipakai. Jika jauh lebih lama, perbarui PyTorch lebih dulu.

### Apa itu `torch.nn`?

`torch.nn` berisi semua blok bangunan untuk *computational graph*. Neural network bisa dilihat sebagai
computational graph: data masuk dari input layer, melewati hidden layer, lalu keluar di output layer.
Tugas kita sebagai praktisi machine learning adalah menggabungkan blok-blok `torch.nn` untuk membuat
neural network yang kita perlukan. Dokumentasinya ada di halaman `torch.nn`.

!!! tip "Motto penjelajah data"
    *Visualize, visualize, visualize.* Hampir selalu lebih mudah memahami data setelah melihat gambarnya.
    Karena itu `matplotlib` ikut diimpor sejak awal.

## Ringkasan

- Alur kerja: data, model, training, prediksi dan evaluasi, simpan dan muat, lalu gabungkan semuanya.
- Jika buntu: jalankan kode, baca docstring, cari di dokumentasi, lalu bertanya.
- `torch.nn` berisi blok bangunan untuk neural network.
