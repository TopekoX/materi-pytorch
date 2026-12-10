# Mengunduh Data

## Learning objectives

- Mengunduh dan mengekstrak data pizza, steak, dan sushi lewat kode.
- Menyiapkan path folder latih dan uji.

Kita butuh data pizza, steak, dan sushi untuk membangun model transfer learning. Sebenarnya data itu sudah ikut ter-clone bersama repositori, tetapi kita menulis ulang kode pengunduhan
sebagai latihan, karena kamu akan sering harus mengunduh data dari sumber luar.

Data ini adalah subset dari dataset Food101: kita mulai dari yang kecil, itulah mengapa proyeknya disebut *Food Vision Mini*.

## Kodenya

```python
import os
import zipfile
from pathlib import Path
import requests

# Siapkan path ke folder data
data_path = Path("data/")
image_path = data_path / "pizza_steak_sushi"

# Jika folder gambar belum ada, unduh dan siapkan
if image_path.is_dir():
    print(f"{image_path} directory exists, skipping download.")
else:
    print(f"Did not find {image_path} directory, creating one...")
    image_path.mkdir(parents=True, exist_ok=True)

    # Unduh data pizza, steak, sushi
    with open(data_path / "pizza_steak_sushi.zip", "wb") as f:
        request = requests.get("https://github.com/mrdbourke/pytorch-deep-learning/raw/main/data/pizza_steak_sushi.zip")
        print("Downloading pizza, steak, sushi data...")
        f.write(request.content)

    # Ekstrak
    with zipfile.ZipFile(data_path / "pizza_steak_sushi.zip", "r") as zip_ref:
        print("Unzipping pizza, steak, sushi data...")
        zip_ref.extractall(image_path)

    # Hapus file zip
    os.remove(data_path / "pizza_steak_sushi.zip")
```

- `mkdir(parents=True, exist_ok=True)` membuat folder induk jika perlu dan tidak error bila folder sudah ada.
- `"wb"` (write binary) dipakai karena kita menulis berkas biner; `request.content` adalah isi mentah dari tautan **raw** GitHub.
- Setelah diekstrak, file zip tidak dibutuhkan lagi sehingga dihapus.
- Tantangan tambahan: jadikan blok ini fungsi `download_data(url)`, atau saat meng-clone repositori, simpan juga folder `data` (bukan hanya `going_modular`).

## Path latih dan uji

```python
train_dir = image_path / "train"
test_dir = image_path / "test"
train_dir, test_dir
```

```text title="Output"
(PosixPath('data/pizza_steak_sushi/train'), PosixPath('data/pizza_steak_sushi/test'))
```

Isinya sama seperti sebelumnya: folder `train` dan `test` dengan subfolder `pizza`, `steak`, `sushi`. Langkah berikutnya sudah bisa ditebak: mengubah folder gambar menjadi DataLoader,
dengan satu trik khusus untuk model pre-trained.

## Ringkasan

- Data diunduh dengan `requests`, disimpan dengan `open(..., "wb")`, lalu diekstrak dengan `zipfile`.
- `train_dir` dan `test_dir` menunjuk folder latih dan uji.
- Pengunduhan bisa dibuat fungsi agar dipakai ulang.
