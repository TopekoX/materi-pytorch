# Device Agnostic

## Learning objectives

- Mengulas seluruh langkah alur kerja yang sudah dikerjakan.
- Menulis kode yang memakai GPU jika ada dan CPU jika tidak.
- Mengaktifkan GPU di Colab.

Beberapa sub-bab berikutnya menyatukan semua yang sudah dipelajari. Tidak ada hal baru, kecuali beberapa bagian kecil.
Kita tidak membahas tiap langkah selama sebelumnya, hanya berlatih agar semuanya melekat.

## Ulasan alur kerja

Yang sudah dilakukan:

- Data disiapkan dan diubah menjadi tensor.
- Model dibangun, lalu loss function dan optimizer dipilih.
- Training loop ditulis dan model dilatih.
- Prediksi dibuat dan model dievaluasi secara visual (titik merah makin menimpa titik hijau).
- Model diperbaiki sedikit lewat eksperimen, yaitu melatih lebih banyak epoch.
- Model disimpan dan dimuat kembali.

Sekarang semuanya diulang lebih cepat. Kamu bisa menjeda dan mencoba menulis ulang sendiri dengan judul seperti
Data, Model, Training, Simpan dan muat.

## Impor

```python
import torch
from torch import nn
import matplotlib.pyplot as plt

torch.__version__
```

Versi torch bergantung pada lingkungan. Jika kodenya tidak berjalan di versimu, periksa dulu versinya.

## Kode device agnostic

Kode *device agnostic* artinya kode yang tidak bergantung pada perangkat tertentu. Jika GPU tersedia, kode memakainya
untuk komputasi yang berpotensi lebih cepat. Jika tidak, kode memakai CPU. Masalah kita sekarang kecil, jadi
GPU belum diperlukan. Tetapi menulis kode device agnostic adalah kebiasaan baik, dan pola ini dipakai terus-menerus.

```python
# Siapkan kode device agnostic
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
```

Jika GPU tersedia:

```text title="Output"
Using device: cuda
```

CUDA adalah *programming framework* dari Nvidia untuk GPU-nya. Hasil cetaknya (`cuda` atau `cpu`) bergantung pada
lingkunganmu.

### Mengaktifkan GPU di Colab

Di Colab, pilih **Runtime > Change runtime type**, lalu pilih GPU dan simpan. Runtime akan dimulai ulang, sehingga
semua kode di atas hilang. Jalankan semuanya dengan **Runtime > Run all**. Karena model dan datanya kecil, ini cepat.
Setelah itu `device` seharusnya bernilai `cuda`.

Versi gratis Colab biasanya sudah memberi akses ke GPU, walau mungkin bukan yang secepat versi berbayar. Itu lebih
dari cukup untuk contoh ini.

Pada sub-bab selanjutnya, kita membangun ulang semuanya dengan kode device agnostic.

## Ringkasan

- `device = "cuda" if torch.cuda.is_available() else "cpu"` membuat kode jalan di GPU atau CPU.
- Aktifkan GPU di Colab lewat **Runtime > Change runtime type**, lalu **Run all** karena runtime dimulai ulang.
- Kebiasaan ini dipakai di seluruh materi selanjutnya.
