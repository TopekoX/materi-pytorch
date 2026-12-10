# Memuat Gambar Kustom

## Learning objectives

- Membaca gambar menjadi tensor dengan `torchvision.io.read_image`.
- Memeriksa bentuk, tipe data, dan nilai tensor gambar.
- Mengetahui format yang diharapkan model sebelum prediksi.

Kita sampai pada salah satu bagian paling seru: memprediksi data kustom, yaitu foto seseorang makan pizza. Model kita dilatih pada pizza, steak, dan sushi, jadi hasil idealnya adalah **pizza**.

Gambar kustom harus berformat sama dengan data yang dipakai melatih model:

- berbentuk tensor,
- bertipe data `torch.float32`,
- berukuran 64 × 64 (dengan 3 kanal warna),
- berada di device yang sama dengan model.

## Pustaka pemuat bergantung domain

Paket untuk memuat data bergantung pada domainmu. Untuk gambar, kita memakai `torchvision`; untuk teks dan audio ada `torchtext` dan `torchaudio`. Dokumentasi `torchvision` punya bagian
*Reading and Writing Images and Videos*. Sebagai bahan belajar tambahan, luangkan sekitar 10 menit untuk menelusuri tiap pustaka domain agar akrab dengan fungsinya.

Fungsi yang kita butuhkan adalah `read_image`: membaca JPEG atau PNG menjadi tensor tiga dimensi (RGB atau grayscale) dengan nilai `uint8`.

## Membaca gambar

```python
import torchvision

# Baca gambar kustom (path harus berupa string, bukan objek Path)
custom_image_uint8 = torchvision.io.read_image(str(custom_image_path))
custom_image_uint8
```

Jika `custom_image_path` dikirim sebagai `PosixPath`, muncul error karena fungsi mengharapkan string. Ubah dengan `str(...)`.

Kita bisa menampilkannya dengan Matplotlib. Karena format PyTorch adalah kanal pertama, gunakan `permute`:

```python
plt.imshow(custom_image_uint8.permute(1, 2, 0));
```

`torchvision.io` singkatan dari *input/output*: kita membaca gambar kustom langsung menjadi tensor.

## Memeriksa metadata

```python
print(f"Custom image tensor:\n{custom_image_uint8}\n")
print(f"Custom image shape: {custom_image_uint8.shape}")
print(f"Custom image dtype: {custom_image_uint8.dtype}")
```

Hasilnya:

- `dtype` adalah `torch.uint8`, sesuai dokumentasi, sehingga nanti perlu diubah menjadi `torch.float32`.
- Bentuknya jauh lebih besar daripada 64 × 64 (tingginya sekitar 4000 piksel dan lebarnya sekitar 3000 piksel, karena foto asli beresolusi tinggi). Modelnya dilatih pada gambar 64 × 64, jadi
  ukurannya harus diubah.
- Nilai pikselnya berupa bilangan bulat 0 sampai 255.

Cobalah mengubah ukuran tensor ke 64 × 64 dengan transform `torchvision`, dan mengubah `uint8` menjadi `float32`. Kita kerjakan di sub-bab berikutnya.

## Ringkasan

- `torchvision.io.read_image(str(path))` membaca gambar menjadi tensor `uint8` berformat `[kanal, tinggi, lebar]`.
- Gambar kustom harus sama dengan data latih: `float32`, ukuran 64 × 64, dan device yang sama.
- Periksa selalu `shape`, `dtype`, dan device sebelum memprediksi.
