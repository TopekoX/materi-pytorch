# Kelas Dataset Kustom

## Learning objectives

- Membuat subclass `torch.utils.data.Dataset` yang meniru `ImageFolder`.
- Menulis `__init__`, `load_image`, `__len__`, dan `__getitem__`.
- Memahami atribut yang ingin dimiliki sebuah dataset.

Kita buat dataset kustom yang meniru `ImageFolder`. Tidak wajib, karena `ImageFolder` sudah ada dan biasanya sudah teruji dengan baik. Tetapi bila butuh
fungsi khusus, atau tidak ada fungsi bawaan, kita akan melakukan *subclass* pada `torch.utils.data.Dataset`.

## Rencana

Menurut dokumentasi, dataset adalah pemetaan dari kunci ke sampel data. Pada kasus kita, kunci berupa target (label) dan sampelnya gambar makanan. Langkahnya:

1. Buat subclass `torch.utils.data.Dataset`.
2. Inisialisasi dengan **direktori target** (sumber data) dan **transformasi** (opsional), seperti pada `ImageFolder`.
3. Buat atribut:
    - `paths`: path semua gambar.
    - `transform`: transformasi yang dipakai.
    - `classes`: list kelas target.
    - `class_to_idx`: dictionary kelas ke label integer.
4. Buat fungsi `load_image()` untuk membuka gambar.
5. Timpa `__len__()` agar mengembalikan jumlah sampel.
6. Timpa `__getitem__()` agar mengembalikan satu sampel untuk indeks tertentu.

Atribut ini mengikuti `ImageFolder`. Apa pun datamu, biasanya kamu butuh: path asal data, transformasi, kelas yang dipakai, dan peta kelas ke indeks.

## Kodenya

```python
# 1. Subclass torch.utils.data.Dataset
class ImageFolderCustom(Dataset):

    # 2. Inisialisasi dengan direktori target dan transformasi
    def __init__(self, targ_dir: str, transform=None) -> None:

        # 3. Buat atribut
        # Ambil semua path gambar (pola: */*.jpg)
        self.paths = list(pathlib.Path(targ_dir).glob("*/*.jpg"))
        # Atur transformasi
        self.transform = transform
        # Buat classes dan class_to_idx dengan fungsi find_classes()
        self.classes, self.class_to_idx = find_classes(targ_dir)

    # 4. Buat fungsi untuk memuat gambar
    def load_image(self, index: int) -> Image.Image:
        "Membuka gambar lewat path dan mengembalikannya."
        image_path = self.paths[index]
        return Image.open(image_path)

    # 5. Timpa __len__()
    def __len__(self) -> int:
        "Mengembalikan jumlah total sampel."
        return len(self.paths)

    # 6. Timpa __getitem__() untuk mengembalikan satu sampel
    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        "Mengembalikan satu sampel data: (data, label), yaitu (X, y)."
        img = self.load_image(index)
        class_name = self.paths[index].parent.name  # format path: data_folder/class_name/image.jpg
        class_idx = self.class_to_idx[class_name]

        # Transformasi jika ada
        if self.transform:
            return self.transform(img), class_idx  # (gambar ditransformasi, label)
        else:
            return img, class_idx                  # (gambar asli, label)
```

Penjelasan:

- `class ImageFolderCustom(Dataset)`: seperti saat membuat model dengan `nn.Module`, kita mewarisi `Dataset` sehingga semua fungsi dasarnya ikut dimiliki.
- `__init__`: menerima direktori target (misalnya `train_dir` atau `test_dir`, karena kelas ini dipakai sekali untuk masing-masing) dan `transform` opsional.
  Pola `*/*.jpg` bekerja seperti sebelumnya: bintang pertama adalah folder kelas (misalnya `pizza`, `steak`, `sushi`), bintang kedua adalah nama berkas apa pun yang berakhir `.jpg`.
  Kita memanfaatkan `find_classes` yang sudah dibuat untuk `classes` dan `class_to_idx`.
- `load_image(index)`: mengambil path dari `self.paths[index]` lalu membukanya dengan `Image.open`.
- `__len__`: jika `len()` dipanggil pada instance dataset, ia mengembalikan jumlah path gambar. Metode ini opsional, tetapi kita menimpanya.
- `__getitem__`: **wajib** jika membuat subclass `Dataset`. Jika kita beri indeks ke dataset, ia harus mengembalikan item tersebut. Keluarannya harus sama dengan
  yang dikembalikan `train_data[0]` pada `ImageFolder`, yaitu tuple `(tensor gambar, label integer)`.
    - Ia memuat gambar dengan `load_image`.
    - Nama kelas diambil dari `self.paths[index].parent.name` (**mengharapkan path berformat** `folder_data/nama_kelas/gambar.jpg`; ubah jika formatmu lain).
    - Label (`class_idx`) diambil dari dictionary `class_to_idx`.
    - Jika `transform` ada, gambar dilewatkan ke transformasi, dan kita kembalikan `(gambar, label)`. Jika tidak, gambar asli dikembalikan.

Inilah kelebihan subclass `Dataset`: kita bisa menyesuaikannya untuk memuat hampir semua data. Polanya mirip untuk data apa pun, hanya fungsi pemuatnya yang berubah.
Tetapi, karena kode yang kita tulis cukup banyak, ada kemungkinan galat, jadi kita harus mengujinya di sub-bab berikutnya.

Jika benar, kita bisa memakainya seperti `ImageFolder`: memberi direktori akar dan transformasi, lalu mendapat instance dataset yang mirip.

## Ringkasan

- Subclass `Dataset` dan timpa `__getitem__` (wajib) serta `__len__` (opsional).
- Atribut penting: `paths`, `transform`, `classes`, `class_to_idx`.
- `__getitem__` mengembalikan tuple `(tensor gambar, label integer)`, sama seperti `ImageFolder`.
