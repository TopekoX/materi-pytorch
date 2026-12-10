# Fungsi Tampilkan Gambar Acak

## Learning objectives

- Menulis fungsi yang menampilkan gambar acak dari sebuah dataset.
- Membatasi jumlah gambar agar tampilan tetap rapi.
- Membandingkan dataset bawaan dengan dataset buatan secara visual.

Kita ikuti motto *visualize, visualize, visualize*. Kita punya kelas dan panjang dataset yang mirip, tetapi tidak ada yang menggantikan melihat datanya.

## Rencana

1. Fungsi menerima dataset (misalnya `train_data` atau `train_data_custom`) dan parameter lain seperti nama kelas dan jumlah gambar.
2. Batasi jumlah gambar maksimal 10 agar tampilan tidak berlebihan.
3. Atur seed acak agar bisa direproduksi.
4. Ambil sampel indeks acak dari dataset.
5. Siapkan plot matplotlib.
6. Lakukan loop pada indeks acak dan plot tiap gambar.
7. Pastikan dimensi gambar sesuai dengan matplotlib: tinggi, lebar, kanal warna.

## Kodenya

```python
def display_random_images(dataset: torch.utils.data.Dataset,
                          classes: List[str] = None,
                          n: int = 10,
                          display_shape: bool = True,
                          seed: int = None):

    # 2. Batasi jumlah gambar maksimal 10
    if n > 10:
        n = 10
        display_shape = False
        print(f"For display purposes, n shouldn't be larger than 10, setting to 10 and removing shape display.")

    # 3. Atur seed
    if seed:
        random.seed(seed)

    # 4. Ambil sampel indeks acak
    random_samples_idx = random.sample(range(len(dataset)), k=n)

    # 5. Siapkan plot
    plt.figure(figsize=(16, 8))

    # 6. Loop pada indeks acak dan plot dengan matplotlib
    for i, targ_sample in enumerate(random_samples_idx):
        targ_image, targ_label = dataset[targ_sample][0], dataset[targ_sample][1]

        # 7. Sesuaikan dimensi tensor untuk plot: [C, H, W] -> [H, W, C]
        targ_image_adjust = targ_image.permute(1, 2, 0)

        # Plot gambar yang sudah disesuaikan
        plt.subplot(1, n, i + 1)
        plt.imshow(targ_image_adjust)
        plt.axis("off")
        if classes:
            title = f"class: {classes[targ_label]}"
            if display_shape:
                title = title + f"\nshape: {targ_image_adjust.shape}"
            plt.title(title)
```

Penjelasan:

- Parameter: `dataset`, `classes` (daftar nama kelas), `n` (jumlah gambar, bawaan 10), `display_shape` (apakah bentuk gambar ditampilkan, berguna untuk memeriksa hasil
  transformasi), dan `seed`.
- Jika `n` lebih dari 10, kita paksa menjadi 10 dan matikan tampilan bentuk, karena jika terlalu banyak tampilan jadi berantakan. Kamu bebas menyesuaikan fungsi ini.
- `random.sample(range(len(dataset)), k=n)` mengambil `n` indeks acak dari rentang jumlah sampel dataset.
- Semua sampel dataset berupa tuple, jadi `dataset[i][0]` adalah gambar dan `dataset[i][1]` adalah label.
- Plot dibuat **di luar loop**, agar tiap iterasi menambahkan subplot ke figur yang sama.
- `permute(1, 2, 0)` mengubah urutan dari kanal pertama (bawaan PyTorch) menjadi kanal terakhir (disukai matplotlib).
- Jika `classes` diberikan, judul memuat nama kelas, ditambah bentuk gambar bila `display_shape` aktif.

## Dataset bawaan

```python
# Dataset buatan ImageFolder
display_random_images(train_data,
                      n=5,
                      classes=class_names,
                      seed=None)
```

Hasilnya lima gambar acak dari dataset `ImageFolder`, masing-masing berukuran 64 × 64 dengan tiga kanal warna. Beri `seed` untuk gambar yang sama setiap kali, atau
`None` agar acak.

## Dataset buatan sendiri

```python
# Dataset buatan ImageFolderCustom
display_random_images(train_data_custom,
                      n=20,
                      classes=class_names,
                      seed=42)
```

```text title="Output"
For display purposes, n shouldn't be larger than 10, setting to 10 and removing shape display.
```

Karena `n=20`, fungsi membatasi menjadi 10 dan menampilkan pesan di atas. Hasilnya sepuluh gambar acak (campuran pizza, steak, dan sushi), tanpa teks bentuk. Matikan
seed untuk mendapat sepuluh gambar lain. Dengan `n=5`, bentuk ditampilkan lagi dan hasilnya sama seperti dataset bawaan.

Dari sudut pandang kualitatif (melihat gambarnya) maupun kuantitatif (panjang dan atribut), dataset buatan kita berfungsi.

Kita sudah mengambil data dari struktur folder ke format tensor. Satu langkah tersisa: dari dataset ke **DataLoader**.

## Ringkasan

- Fungsi `display_random_images` memplot sampel acak dari dataset apa pun yang berisi pasangan `(tensor gambar, label)`.
- Plot memakai `permute(1, 2, 0)` agar sesuai dengan matplotlib dan membatasi jumlah gambar maksimal 10.
- Dataset buatan sendiri menghasilkan gambar yang sama jenisnya dengan dataset bawaan.
