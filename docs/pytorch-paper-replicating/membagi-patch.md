# Membagi Gambar Menjadi Patch

## Learning objectives

- Memvisualisasikan pemotongan gambar menjadi patch.
- Memahami indexing tensor yang dipakai.

Sebelum membuat layer, kita bangun **intuisi** dulu dengan matplotlib.

![Gambar 224 x 224 dibagi menjadi kisi 14 x 14 patch berukuran 16 x 16](../assets/images/vit-patching.svg)

## Langkah 1: ambil baris paling atas

```python
image_permuted = image.permute(1, 2, 0)   # [C, H, W] -> [H, W, C]
patch_size = 16

plt.figure(figsize=(patch_size, patch_size))
plt.imshow(image_permuted[:patch_size, :, :]);
```

Cara membaca `image_permuted[:patch_size, :, :]`:

- `:patch_size` pada dimensi tinggi: ambil piksel 0 sampai 15.
- `:` pada dimensi lebar: ambil semua.
- `:` pada dimensi warna: ambil semua.

Hasilnya sebuah pita tipis setinggi 16 piksel selebar gambar.

## Langkah 2: potong baris itu menjadi patch

```python
img_size = 224
patch_size = 16
num_patches = img_size / patch_size
assert img_size % patch_size == 0, "Image size must be divisible by patch size"
print(f"Patch per baris: {num_patches}")

fig, axs = plt.subplots(nrows=1,
                        ncols=img_size // patch_size,   # satu kolom per patch
                        figsize=(num_patches, num_patches),
                        sharex=True,
                        sharey=True)

for i, patch in enumerate(range(0, img_size, patch_size)):
    axs[i].imshow(image_permuted[:patch_size, patch:patch+patch_size, :])
    axs[i].set_xlabel(i+1)
    axs[i].set_xticks([])
    axs[i].set_yticks([])
```

```text title="Output"
Patch per baris: 14.0
```

- `assert` memastikan ukuran gambar habis dibagi ukuran patch. Kalau tidak, akan ada potongan yang tidak utuh.
- `plt.subplots` membuat beberapa kotak gambar sekaligus, di sini 14 kotak sejajar.
- `range(0, img_size, patch_size)` menghasilkan 0, 16, 32, sampai 208: titik awal tiap patch.
- `enumerate` memberi nomor urut `i` untuk memilih kotak gambar.
- `patch:patch+patch_size` mengambil lebar 0–15, lalu 16–31, dan seterusnya.

## Langkah 3: seluruh gambar

Sekarang geser ke dua arah, sehingga butuh **dua loop**: satu untuk tinggi, satu untuk lebar.

```python
fig, axs = plt.subplots(nrows=img_size // patch_size,
                        ncols=img_size // patch_size,
                        figsize=(num_patches, num_patches),
                        sharex=True,
                        sharey=True)

for i, patch_height in enumerate(range(0, img_size, patch_size)):     # tinggi
    for j, patch_width in enumerate(range(0, img_size, patch_size)):  # lebar
        axs[i, j].imshow(image_permuted[patch_height:patch_height+patch_size,
                                        patch_width:patch_width+patch_size,
                                        :])
        axs[i, j].set_ylabel(i+1, rotation="horizontal",
                             horizontalalignment="right",
                             verticalalignment="center")
        axs[i, j].set_xlabel(j+1)
        axs[i, j].set_xticks([])
        axs[i, j].set_yticks([])
        axs[i, j].label_outer()

fig.suptitle(f"{class_names[label]} -> Patchified", fontsize=16)
plt.show()
```

`axs[i, j]` menunjuk kotak pada baris `i` kolom `j`. `label_outer` hanya menampilkan label di tepi luar.

Hasilnya 14 baris x 14 kolom = **196 patch**. Menggambar 196 kotak bisa memakan puluhan detik. Kode ini hanya untuk **visualisasi**; kalau dipakai di dalam model, training akan terlalu lambat.

## Latihan

Pikirkan: layer apa yang pernah kita pakai, yang bergeser di atas gambar seperti sebuah jendela?

## Ringkasan

- Gambar 224 x 224 dengan patch 16 menghasilkan kisi 14 x 14.
- Ukuran gambar harus habis dibagi ukuran patch.
