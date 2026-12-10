# Menjelajahi Data

## Learning objectives

- Menelusuri isi direktori dengan `os.walk`.
- Mengenal format standar klasifikasi gambar.
- Menyiapkan path data latih dan data uji.

Kita mulai langkah **menyatu dengan data** (*becoming one with the data*), yaitu persiapan dan eksplorasi data. Ada kutipan jenaka (karangan) yang
berbunyi kira-kira: jika punya 8 jam untuk membangun model machine learning, habiskan 6 jam pertama untuk menyiapkan datanya. Cara menjelajah bergantung
pada data yang dimiliki. Karena kita punya banyak folder, mari telusuri satu per satu.

## `os.walk`

```python
import os

def walk_through_dir(dir_path):
    """Menelusuri dir_path dan menampilkan isinya."""
    for dirpath, dirnames, filenames in os.walk(dir_path):
        print(f"There are {len(dirnames)} directories and {len(filenames)} images in '{dirpath}'.")

walk_through_dir(image_path)
```

`os.walk` menelusuri pohon direktori dari akar yang diberikan dan menghasilkan tuple tiga: path direktori, nama-nama subdirektori, dan nama-nama
file. Fungsi di atas mencetak jumlah subdirektori dan jumlah gambar di tiap direktori.

Yang kita temukan pada data ini:

- `data/pizza_steak_sushi`: 2 direktori (`train` dan `test`), 0 gambar.
- `train` dan `test`: masing-masing 3 direktori (`pizza`, `steak`, `sushi`).
- `test/steak`: 19 gambar uji untuk steak.
- `train`: 78 gambar pizza, 75 gambar steak, dan 72 gambar sushi.

Jadi ada sekitar 75 gambar latih dan sekitar 25 gambar uji per kelas. Gambar-gambar ini dipilih secara acak, 10% dari tiga kelas Food 101.

## Path latih dan uji

```python
# Siapkan path latih dan uji
train_dir = image_path / "train"
test_dir = image_path / "test"
train_dir, test_dir
```

## Format standar klasifikasi gambar

Struktur datanya mengikuti **format standar klasifikasi gambar**:

```text
pizza_steak_sushi/
├── train/
│   ├── pizza/
│   │   ├── 1008844.jpg
│   │   └── ...
│   ├── steak/
│   │   └── ...
│   └── sushi/
│       └── ...
└── test/
    ├── pizza/
    ├── steak/
    └── sushi/
```

- Ada folder dataset utama, lalu folder `train` untuk gambar latih dan `test` untuk gambar uji (kamu juga boleh menambah folder validasi).
- **Nama kelas adalah nama folder**: semua gambar pizza berada di folder `pizza`, dan seterusnya.
- Contoh lain: untuk membedakan anjing dan kucing, buat `train/dog` dan `train/cat`, lalu hal yang sama untuk data uji.

Format ini juga menjadi bentuk yang diharapkan oleh `torchvision.datasets.ImageFolder` (bagian "Base classes for custom datasets" di dokumentasi
`torchvision.datasets`). Struktur penyimpanan data tertentu memang punya standar tersendiri, dan data kita dibuat meniru gaya itu. Jika memakai seluruh
Food 101, akan ada 101 folder kelas.

Data milikmu bisa berformat lain (folder berkas teks atau audio, misalnya), tetapi prinsipnya sama: kita menulis kode untuk membawa data itu ke tensor
PyTorch.

Selain menelusuri folder, cara lain menjelajahi data visual adalah **memvisualisasikan gambarnya**. Itu yang kita lakukan berikutnya.

## Ringkasan

- `os.walk` menelusuri direktori dan melaporkan isinya.
- Data kita: sekitar 75 gambar latih dan sekitar 25 gambar uji per kelas.
- Format standar klasifikasi gambar: `train/<kelas>/gambar` dan `test/<kelas>/gambar`, dengan nama kelas sebagai nama folder.
