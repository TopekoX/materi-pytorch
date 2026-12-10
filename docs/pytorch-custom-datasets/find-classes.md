# Fungsi find_classes

## Learning objectives

- Memindai direktori dengan `os.scandir` untuk mendapatkan nama kelas.
- Menulis fungsi yang mengembalikan list kelas dan dictionary kelas ke indeks.
- Menambahkan pengecekan galat dasar.

Kita tulis fungsi bantu yang meniru fungsi `ImageFolder` untuk mendapatkan kelas. Jika kita beri path folder seperti `train`, fungsi ini mengembalikan nama
kelas sebagai list dan juga dictionary yang memetakan kelas ke indeks integer.

## Langkah

1. Ambil nama kelas dengan `os.scandir()` pada direktori target. Idealnya direktori itu berformat standar klasifikasi gambar (seperti kelas `ImageFolder`, data kita
   harus sudah dalam format `train`/`test` lalu folder per kelas).
2. Munculkan error jika nama kelas tidak ditemukan, sebagai petunjuk bahwa struktur direktori mungkin salah.
3. Ubah nama kelas menjadi dictionary indeks, lalu kembalikan keduanya.

## Mencoba `os.scandir`

```python
target_directory = train_dir
print(f"Target directory: {target_directory}")

class_names_found = sorted([entry.name for entry in list(os.scandir(target_directory))])
class_names_found
```

```text title="Output"
['pizza', 'steak', 'sushi']
```

`os.scandir` mengembalikan entri (isi) direktori. Di folder `train` ada tiga entri, satu per kelas. Kita ambil namanya dan urutkan.

## Menjadikannya fungsi

```python
def find_classes(directory: str) -> Tuple[List[str], Dict[str, int]]:
    """Mencari nama folder kelas pada sebuah direktori target."""
    # 1. Ambil nama kelas dengan memindai direktori target
    classes = sorted(entry.name for entry in os.scandir(directory) if entry.is_dir())

    # 2. Munculkan error jika nama kelas tidak ditemukan
    if not classes:
        raise FileNotFoundError(f"Couldn't find any classes in {directory}... please check file structure.")

    # 3. Buat dictionary label indeks (komputer lebih suka angka daripada string sebagai label)
    class_to_idx = {class_name: i for i, class_name in enumerate(classes)}
    return classes, class_to_idx
```

- Type hint `Tuple[List[str], Dict[str, int]]` menyatakan fungsi mengembalikan list string dan dictionary yang memetakan string ke integer.
- `entry.is_dir()` memastikan entri itu adalah direktori.
- Jika `classes` kosong, kita memunculkan `FileNotFoundError` dengan pesan untuk memeriksa struktur berkas.
- `enumerate(classes)` memberi indeks: kelas pertama (`pizza`) ke 0, `steak` ke 1, dan `sushi` ke 2.

Mencobanya:

```python
find_classes(train_dir)
```

```text title="Output"
(['pizza', 'steak', 'sushi'], {'pizza': 0, 'steak': 1, 'sushi': 2})
```

Kita baru saja meniru fungsionalitas `ImageFolder` untuk mendapatkan kelas. Hal yang sama bisa kita lakukan untuk `test_dir`. Fungsi bantu ini akan dipakai oleh
kelas dataset buatan sendiri di sub-bab berikutnya.

## Ringkasan

- `os.scandir` memindai direktori, `entry.is_dir()` menyaring hanya folder.
- `find_classes` mengembalikan list kelas terurut dan dictionary kelas ke indeks, serta memunculkan error jika tak ada kelas.
- Komputer lebih suka label berupa angka, jadi kita petakan nama kelas ke integer.
