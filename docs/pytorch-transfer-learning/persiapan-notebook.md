# Persiapan Notebook

## Learning objectives

- Menyiapkan notebook transfer learning dengan GPU.
- Memeriksa versi `torch` dan `torchvision` yang dibutuhkan.
- Memahami API multi-weight pada `torchvision`.

Buat notebook baru di Google Colab dan beri judul *PyTorch Transfer Learning*. Pastikan memakai GPU lewat **Change runtime type**.

## Catatan istilah

> **Transfer learning**: mengambil parameter yang dipelajari satu model pada dataset lain dan menerapkannya ke masalah kita sendiri. Teknik yang sangat kuat.
> **Model pre-trained** juga sering disebut **foundation model**.

## Versi yang dibutuhkan

Kita membutuhkan versi `torchvision` terbaru, yaitu **0.13 atau lebih baru** (dan `torch` 1.12 atau lebih baru). Versi ini memiliki API baru bernama **multi-weight support**:
satu arsitektur yang sama bisa dipakai dengan beberapa set bobot pre-trained berbeda. Istilah *weights* di sini adalah pola yang sudah dipelajari model pada dataset lain.
Kita akan memakainya langsung nanti.

Periksa versi yang terpasang:

```python
import torch
import torchvision
print(torch.__version__)
print(torchvision.__version__)
```

```text title="Output"
(bergantung pada lingkungan)
```

Jika versinya sudah memenuhi (`torch` 1.12+ dan `torchvision` 0.13+), kamu tidak perlu langkah berikutnya. Jika belum, pasang versi yang lebih baru:

```python
try:
    import torch
    import torchvision
    assert int(torch.__version__.split(".")[1]) >= 12, "torch version should be 1.12+"
    assert int(torchvision.__version__.split(".")[1]) >= 13, "torchvision version should be 0.13+"
    print(f"torch version: {torch.__version__}")
    print(f"torchvision version: {torchvision.__version__}")
except:
    print(f"[INFO] torch/torchvision versions not as required, installing nightly versions.")
    !pip3 install -U torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu113
    import torch
    import torchvision
    print(f"torch version: {torch.__version__}")
    print(f"torchvision version: {torchvision.__version__}")
```

- Blok ini mencoba mengimpor, memastikan versinya memenuhi syarat dengan `assert`, dan memasang versi yang lebih baru jika tidak.
- Instalasi bisa memakan beberapa menit tergantung koneksi.
- Setelah memasang paket baru di Colab, **restart runtime**, lalu jalankan ulang sel pemeriksaan agar versi baru terbaca.
- Seiring waktu, Colab akan menyertakan versi yang sesuai secara bawaan, sehingga langkah ini tidak lagi diperlukan.

(Skrip pemasangan di atas hanya relevan jika versimu lama; perintah dan indeks paket bisa berbeda mengikuti rilis terbaru, jadi rujuk situs PyTorch untuk perintah instalasi terkini.)

Selanjutnya kita menyiapkan impor dan kode dari bab-bab sebelumnya.

## Ringkasan

- Gunakan GPU dan versi `torch` 1.12+ serta `torchvision` 0.13+.
- Versi baru `torchvision` membawa API multi-weight: satu arsitektur, beberapa pilihan bobot pre-trained.
- Setelah memasang paket di Colab, restart runtime lalu periksa ulang versinya.
