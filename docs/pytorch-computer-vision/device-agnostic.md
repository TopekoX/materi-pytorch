# Device Agnostic

## Learning objectives

- Mengaktifkan GPU dan menjalankan ulang sel setelah runtime di-reset.
- Menyiapkan kode device agnostic di tengah notebook.
- Merencanakan model berikutnya dengan non-linearitas di GPU.

Model baseline kita dilatih di CPU. Sekarang kita ingin membangun model kedua dan melatihnya di **GPU**.

## Mengaktifkan GPU

Periksa apakah GPU tersedia dengan `nvidia-smi` atau `torch.cuda.is_available()`. Jika belum, ubah runtime Colab menjadi **GPU**
(*Change runtime type*), lalu simpan. Notebook akan di-reset dan terhubung kembali. Hasil `nvidia-smi` bergantung pada GPU yang
kamu dapatkan.

Karena runtime di-reset, semua sel di atas hilang dan perintah berikutnya akan memunculkan error seperti `torch is not defined`.
Jalankan ulang semuanya dengan **Run before**, agar data dan `helper_functions.py` diunduh kembali. Itu tidak lama karena dataset
kecil dan sudah ada di `torchvision.datasets`. Untuk dataset yang lebih besar, mengunduh ulang bisa lama, dan model yang lebih besar
juga melatihnya lebih lama. Pegangan untuk eksperimen: **mulailah dari yang kecil, lalu perbesar jika perlu.**

## Kode device agnostic

Di praktiknya ini biasanya ditulis di awal notebook. Di sini sengaja ditaruh di tengah karena kita ingin mencoba model di CPU dulu
sebelum pindah ke GPU.

```python
import torch

# Kode device agnostic
device = "cuda" if torch.cuda.is_available() else "cpu"
device
```

Jika GPU aktif, hasilnya `'cuda'`, jika tidak `'cpu'`. Dengan begitu, perangkat keras apa pun yang tersedia akan dimanfaatkan.

## Model berikutnya

Pertanyaan sebelumnya: apakah dataset ini butuh non-linearitas untuk mengenali kemeja, tas, dan sepatu? Baseline tanpa non-linearitas
ternyata sudah cukup baik, dengan akurasi uji sekitar 83% (dari 100 gambar, sekitar 83 diprediksi benar). Apakah model dengan
non-linearitas dan berjalan di GPU bisa lebih baik?

Tantangannya: buat model dengan fungsi non-linear, jalankan di GPU, dan lihat hasilnya. Kita kerjakan bersama di sub-bab berikutnya.

## Ringkasan

- Ubah runtime ke GPU, lalu jalankan ulang sel dengan **Run before**.
- `device = "cuda" if torch.cuda.is_available() else "cpu"` membuat kode berjalan di perangkat apa pun.
- Berikutnya: model dengan non-linearitas di GPU, untuk dibandingkan dengan baseline.
