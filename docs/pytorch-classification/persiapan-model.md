# Persiapan Model

## Learning objectives

- Menyusun langkah-langkah membangun model klasifikasi.
- Menyiapkan kode device agnostic dan mengaktifkan GPU di Colab.

Sekarang masuk ke langkah membangun model. Ada beberapa langkah, tetapi tidak ada yang benar-benar baru.

## Langkah-langkahnya

1. Siapkan kode **device agnostic** agar kode berjalan di akselerator (GPU) jika ada.
2. **Bangun model** dengan membuat subclass `nn.Module`. Semua model PyTorch adalah subclass `nn.Module`.
3. Tentukan **loss function dan optimizer**.
4. Buat **training loop dan testing loop** (di sub-bab selanjutnya).

Langkah-langkah ini sejalan dengan alur kerja yang sudah dikenal. Kita memilih atau membangun model yang cocok
untuk masalah, memilih loss function dan optimizer, lalu membuat training loop.

## Kode device agnostic

```python
import torch
from torch import nn

# Siapkan kode device agnostic
device = "cuda" if torch.cuda.is_available() else "cpu"
device
```

```text title="Output"
'cuda'
```

Jika tidak ada GPU, kode otomatis memakai CPU. Jika ada akselerator, komputasi berpotensi lebih cepat. Nanti `device`
ini dipakai untuk memindahkan model dan data ke perangkat target. Dengan begitu, siapa pun yang menjalankan kodemu (atau kamu
sendiri di lain waktu) dapat memakainya di perangkat apa pun.

Hasilnya `'cpu'` atau `'cuda'`, bergantung pada lingkunganmu.

## Mengaktifkan GPU di Colab

Pilih **Runtime > Change runtime type**, pilih GPU, lalu simpan. Runtime dimulai ulang dan terhubung kembali. Jika hanya
menjalankan sel `device`, variabel seperti `X_train` belum ada karena runtime baru. Jalankan semua sel dengan
**Run all**, atau **Run before** untuk menjalankan semua sel sebelum sel yang sedang aktif.

!!! note "Notebook terputus"
    Jika notebook terputus setelah jeda, pilih **Runtime > Run before** untuk menjalankan ulang sel-sel di atasnya.
    Karena belum ada komputasi besar, hanya butuh waktu singkat.

Setelah itu `device` seharusnya bernilai `cuda`, dan `X_train` sudah terdefinisi lagi.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan.

```python
import torch
from torch import nn

# Siapkan kode device agnostic
device = "cuda" if torch.cuda.is_available() else "cpu"
device
```

## Ringkasan

- Langkah membangun model: device agnostic, subclass `nn.Module`, loss function dan optimizer, lalu training dan testing loop.
- `device = "cuda" if torch.cuda.is_available() else "cpu"` membuat kode jalan di GPU atau CPU.
- Aktifkan GPU lewat **Runtime > Change runtime type**, lalu jalankan ulang sel dengan **Run all** atau **Run before**.
