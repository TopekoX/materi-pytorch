# Fungsi Mengunduh Data

## Learning objectives

- Menjadikan kode pengunduhan data sebagai fungsi `download_data`.
- Memahami tiap langkah: path, unduh, ekstrak, hapus zip.

Kita membutuhkan gambar pizza, steak, dan sushi untuk menjalankan eksperimen Food Vision mini. Di bab sebelumnya kita punya tantangan untuk membuat fungsi pengunduh data; berikut salah satu versinya.

```python
import os
import zipfile
from pathlib import Path
import requests

def download_data(source: str,
                  destination: str,
                  remove_source: bool = True) -> Path:
    """Mengunduh dataset zip dari `source` lalu mengekstraknya ke `destination`.

    Returns:
        pathlib.Path ke direktori data hasil ekstraksi.
    """
    # Path ke folder data
    data_path = Path("data/")
    image_path = data_path / destination

    # Jika folder gambar belum ada, unduh dan siapkan
    if image_path.is_dir():
        print(f"[INFO] {image_path} directory exists, skipping download.")
    else:
        print(f"[INFO] Did not find {image_path} directory, creating one...")
        image_path.mkdir(parents=True, exist_ok=True)

        # Unduh data
        target_file = Path(source).name
        with open(data_path / target_file, "wb") as f:
            request = requests.get(source)
            print(f"[INFO] Downloading {target_file} from {source}...")
            f.write(request.content)

        # Ekstrak
        with zipfile.ZipFile(data_path / target_file, "r") as zip_ref:
            print(f"[INFO] Unzipping {target_file} data...")
            zip_ref.extractall(image_path)

        # Hapus file zip jika diminta
        if remove_source:
            os.remove(data_path / target_file)

    return image_path
```

Cara kerjanya:

- `source` adalah tautan zip (contoh: tautan **raw** GitHub), `destination` adalah nama folder tujuan di dalam `data/`.
- `Path(source).name` mengambil nama file dari tautan, dipakai sebagai nama file zip yang disimpan.
- Jika folder tujuan sudah ada, unduhan dilewati. Jika belum, folder dibuat, file diunduh dengan `requests`, diekstrak dengan `zipfile`, lalu zip dihapus (opsional lewat `remove_source`).
- Fungsi mengembalikan `image_path`.

Pemakaiannya:

```python
image_path = download_data(
    source="https://github.com/mrdbourke/pytorch-deep-learning/raw/main/data/pizza_steak_sushi.zip",
    destination="pizza_steak_sushi")
image_path
```

```text title="Output"
PosixPath('data/pizza_steak_sushi')
```

Pada pemanggilan pertama, pesan `[INFO]` menunjukkan folder dibuat, file diunduh, dan diekstrak. Jika dijalankan lagi, unduhan dilewati.

!!! tip "Bisa diperbaiki"
    Fungsi ini punya kekurangan: jika folder tujuan ada tetapi **kosong**, unduhan tetap dilewati. Memperbaikinya (misalnya dengan memeriksa apakah folder berisi file) adalah latihan yang bagus.

Pada folder `data/pizza_steak_sushi/test` ada subfolder `pizza`, `steak`, dan `sushi` berisi gambar.

**Tantangan berikutnya:** ubah data ini menjadi DataLoader PyTorch, dengan transformasi manual maupun otomatis.

## Ringkasan

- `download_data(source, destination, remove_source=True)` mengunduh, mengekstrak, dan mengembalikan path data.
- Mengubah kode berulang menjadi fungsi membuat bab ini lebih ringkas.
