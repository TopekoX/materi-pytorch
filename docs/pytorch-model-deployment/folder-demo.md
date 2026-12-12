# Folder Demo

## Learning objectives

- Membuat folder demo dengan kode.
- Mengisi folder `examples`.

## Membuat folder

```python
import shutil
from pathlib import Path

foodvision_mini_demo_path = Path("demos/foodvision_mini/")

# Hapus jika sudah ada, lalu buat baru
if foodvision_mini_demo_path.exists():
    shutil.rmtree(foodvision_mini_demo_path)

foodvision_mini_demo_path.mkdir(parents=True,
                                exist_ok=True)

!ls demos/foodvision_mini/
```

- `shutil` adalah modul Python untuk operasi file dan folder tingkat tinggi.
- `rmtree` menghapus folder **beserta seluruh isinya**, supaya kita selalu mulai bersih. Pastikan path-nya benar sebelum menjalankan.
- `parents=True` membuat folder induk bila belum ada; `exist_ok=True` mencegah error bila folder sudah ada.

## Menyalin gambar contoh

Gambar contoh diambil dari data test. Tiga gambar berikut dipilih secara manual, satu per kelas:

```python
foodvision_mini_examples_path = foodvision_mini_demo_path / "examples"
foodvision_mini_examples_path.mkdir(parents=True, exist_ok=True)

foodvision_mini_examples = [Path('data/pizza_steak_sushi_20_percent/test/sushi/592799.jpg'),
                            Path('data/pizza_steak_sushi_20_percent/test/steak/3622237.jpg'),
                            Path('data/pizza_steak_sushi_20_percent/test/pizza/2582289.jpg')]

for example in foodvision_mini_examples:
    destination = foodvision_mini_examples_path / example.name
    print(f"[INFO] Copying {example} to {destination}")
    shutil.copy2(src=example, dst=destination)
```

- `example.name` mengambil nama filenya saja, misalnya `592799.jpg`.
- `shutil.copy2` **menyalin** (bukan memindahkan), sekaligus berusaha menjaga informasi file. Data test tetap utuh.

## Memeriksa format daftar contoh

```python
import os

example_list = [["examples/" + example] for example in os.listdir(foodvision_mini_examples_path)]
example_list
```

`os.listdir` mendaftar isi folder. Path diawali `"examples/"` karena nanti `app.py` berada satu tingkat di atas folder `examples`, sehingga path-nya harus relatif terhadap `app.py`.

## Ringkasan

- Folder demo dibuat dengan kode agar bisa diulang dari awal.
- Tiga gambar contoh disalin ke `examples/`.
