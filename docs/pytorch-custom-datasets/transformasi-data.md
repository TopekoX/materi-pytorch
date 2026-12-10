# Transformasi Data

## Learning objectives

- Memahami dua langkah mengubah data menjadi sesuatu yang bisa dipakai PyTorch.
- Membuat transformasi gambar dengan `torchvision.transforms.Compose`.
- Memahami apa yang dilakukan `Resize`, `RandomHorizontalFlip`, dan `ToTensor`.

## Dua langkah

Sebelum data gambar bisa dipakai PyTorch (dan ini berlaku untuk data visi lain, teks, maupun audio), kita harus:

1. **Mengubah data target menjadi tensor.** Pada kasus kita, representasi numerik dari gambar.
2. **Mengubahnya menjadi `torch.utils.data.Dataset`**, lalu menjadi **`torch.utils.data.DataLoader`**. Dataset menampung data dalam bentuk tensor, dan
   DataLoader membuat versi yang bisa diiterasi dan dibagi menjadi batch.

Di dokumentasi `torchvision.datasets` ada dataset bawaan dan juga *base classes for custom datasets*. Pustaka domain lain (audio, teks, rekomendasi) punya
pola serupa. Salah satu kelas dasar itu adalah `ImageFolder`, yang memiliki parameter `transform`. Parameter ini umum di banyak tipe data: kita memberi
transformasi yang diterapkan pada sampel data saat dimuat dari folder target. Cara termudah memahaminya adalah lewat contoh.

## Membuat transformasi

```python
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Tulis transformasi untuk gambar
data_transform = transforms.Compose([
    # Ubah ukuran gambar menjadi 64x64
    transforms.Resize(size=(64, 64)),
    # Balik gambar secara acak pada sumbu horizontal
    transforms.RandomHorizontalFlip(p=0.5),  # p = probabilitas membalik
    # Ubah gambar menjadi torch.Tensor
    transforms.ToTensor()  # juga menskalakan nilai piksel dari [0, 255] ke [0.0, 1.0]
])
```

`transforms.Compose` menggabungkan beberapa transformasi dalam sebuah list (kamu juga bisa memakai `nn.Sequential`). Tiga transformasi di atas:

1. **`Resize(size=(64, 64))`**. Ukuran 64 × 64 dipilih karena arsitektur TinyVGG di bab sebelumnya (versi CNN Explainer) memakai gambar berukuran itu, sehingga model
   yang sama bisa dipakai nanti. Ukuran lain, misalnya 224 × 224 (juga umum pada model visi komputer), tinggal diganti pada argumen `size`.
2. **`RandomHorizontalFlip(p=0.5)`**. Membalik gambar secara horizontal dengan peluang 50%. Ini bentuk **data augmentation**, yaitu menambah keragaman
   dataset secara buatan. Efeknya lebih mudah dipahami lewat visualisasi di sub-bab berikutnya.
3. **`ToTensor()`**. Mengubah gambar PIL (atau array NumPy) dengan bentuk `[tinggi, lebar, kanal]` dan nilai 0 sampai 255 menjadi `torch.FloatTensor` berbentuk
   `[kanal, tinggi, lebar]` dengan nilai 0.0 sampai 1.0. (Transformasi ini tidak mendukung TorchScript, yaitu cara mengubah kode PyTorch menjadi skrip yang
   bisa dijalankan terpisah.)

## Mencobanya pada satu gambar

Kita tidak bisa memberi array NumPy ke transformasi ini, karena ia mengharapkan gambar PIL (kita akan mendapat error "Image should be PIL Image"). Beri
gambar PIL langsung:

```python
data_transform(img).shape
```

```text title="Output"
torch.Size([3, 64, 64])
```

Jika `Resize` diubah menjadi `(224, 224)`, bentuknya menjadi `torch.Size([3, 224, 224])`. Betapa mudahnya modul transformasi `torchvision` ini.
Kembalikan ke 64 × 64, lalu periksa tipe datanya:

```python
data_transform(img).dtype
```

```text title="Output"
torch.float32
```

Sekarang kita punya cara mengubah gambar menjadi tensor, tetapi baru untuk satu gambar. Langkah berikutnya, kita visualisasikan hasilnya pada beberapa
gambar sekaligus, lalu lakukan untuk semua gambar di folder data.

## Ringkasan

- Dua langkah: ubah data menjadi tensor, lalu menjadi `Dataset` dan `DataLoader`.
- `transforms.Compose` menggabungkan transformasi: `Resize`, `RandomHorizontalFlip`, `ToTensor`.
- `ToTensor` mengubah `[H, W, C]` (0 sampai 255) menjadi `[C, H, W]` (0.0 sampai 1.0) bertipe `torch.float32`.
- `Resize` (64 × 64) dipilih agar sesuai dengan ukuran masukan TinyVGG.
