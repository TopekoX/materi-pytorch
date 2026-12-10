# Visualisasi Transformasi

## Learning objectives

- Menulis fungsi yang membandingkan gambar asli dan gambar hasil transformasi.
- Mengatur ulang dimensi tensor dengan `permute` agar bisa diplot.
- Memahami pertukaran antara ukuran gambar, kecepatan, dan informasi.

Kita ingin memvisualisasikan gambar yang sudah ditransformasi, sesuai motto data explorer. Dokumentasi *Transforming and augmenting images* di
`torchvision` memuat banyak sekali transformasi (termasuk transformasi untuk augmentasi data) dan halaman *Illustration of transforms* menampilkannya secara
visual. Itu bacaan tambahan yang baik.

## Fungsi visualisasi

Fungsi berikut memilih beberapa path gambar secara acak, membuka tiap gambar, mentransformasikannya, lalu memplot versi asli dan versi hasil transformasi
berdampingan.

```python
def plot_transformed_images(image_paths, transform, n=3, seed=None):
    """Memilih gambar acak dari image_paths, mentransformasikannya,
    lalu memplot versi asli vs versi hasil transformasi."""
    if seed:
        random.seed(seed)
    random_image_paths = random.sample(image_paths, k=n)
    for image_path in random_image_paths:
        with Image.open(image_path) as f:
            fig, ax = plt.subplots(nrows=1, ncols=2)
            ax[0].imshow(f)
            ax[0].set_title(f"Original\nSize: {f.size}")
            ax[0].axis(False)

            # Transformasikan lalu plot. Ubah bentuk untuk matplotlib:
            # [C, H, W] -> [H, W, C]
            transformed_image = transform(f).permute(1, 2, 0)
            ax[1].imshow(transformed_image)
            ax[1].set_title(f"Transformed\nShape: {transformed_image.shape}")
            ax[1].axis("off")

            fig.suptitle(f"Class: {image_path.parent.stem}", fontsize=16)

plot_transformed_images(image_paths=image_path_list,
                        transform=data_transform,
                        n=3,
                        seed=42)
```

Penjelasan:

- `random.sample` mengambil `n` path secara acak. Seed bisa diatur atau tidak. Kita memakai keacakan untuk visualisasi.
- Untuk tiap gambar, kita buat satu baris dengan dua kolom (`subplots(nrows=1, ncols=2)`): kiri gambar asli, kanan hasil transformasi.
- Judul kolom memuat ukuran. `suptitle` memberi judul keseluruhan: nama kelas dari `image_path.parent.stem`, seperti yang kita lakukan sebelumnya.
- Plot yang bagus layak dibuat, jadi `fontsize` diperbesar.

### Memperbaiki error bentuk

Jika `permute` dilewatkan, kamu akan mendapat error bentuk tidak valid (*invalid shape*). Kita sudah sering melihatnya. `ToTensor` mengubah gambar menjadi
**color channels first** (`[C, H, W]`), sedangkan matplotlib menginginkan **color channels last** (`[H, W, C]`). Solusinya `permute`, yaitu menukar urutan
sumbu:

```python
transformed_image = transform(f).permute(1, 2, 0)
```

Dimensi 1 (tinggi) pindah ke posisi 0, dimensi 2 (lebar) ke posisi 1, dan dimensi 0 (kanal) ke posisi terakhir: dari `C, H, W` menjadi `H, W, C`.
Datanya persis sama, hanya urutan dimensinya yang berubah.

## Hasilnya

Kolom kiri adalah gambar asli (misalnya 512 × 512), kolom kanan adalah gambar yang sudah diubah ukurannya menjadi 64 × 64 dengan bentuk
`[64, 64, 3]` dan tampak lebih berpiksel. Beberapa gambar juga terbalik secara horizontal, itulah efek `RandomHorizontalFlip`.

Pertanyaannya: apakah gambar yang sudah dikecilkan masih terlihat seperti aslinya? Bagi kita mungkin ya, tetapi yang penting apakah gambar itu masih tampak
seperti aslinya **bagi model**.

- Gambar 64 × 64 punya lebih sedikit informasi, sehingga model dapat menghitung **lebih cepat**.
- Tetapi performa bisa menurun karena informasi yang dikodekan lebih sedikit.
- Ukuran gambar bisa dikontrol sebagai **hyperparameter** yang bisa disetel untuk melihat apakah model membaik. Kita memilih 64 × 64 karena sesuai dengan
  CNN Explainer.

Ada banyak transformasi lain: pemotongan tengah (*center crop*), pemotongan di lima lokasi, grayscale, perubahan warna, dan seterusnya. Jelajahi halaman
*Illustration of transforms* sebagai bacaan tambahan.

Kita akan memakai `data_transform` ini saat memuat semua gambar ke dalam `Dataset` PyTorch dengan fungsi bantu `torchvision.datasets`.

## Ringkasan

- `plot_transformed_images` membandingkan gambar asli dan gambar hasil transformasi.
- `permute(1, 2, 0)` mengubah `[C, H, W]` menjadi `[H, W, C]` untuk matplotlib.
- Gambar yang lebih kecil lebih cepat diproses tetapi menyimpan lebih sedikit informasi. Ukuran gambar adalah hyperparameter.
