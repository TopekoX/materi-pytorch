# Mengunduh Data

## Learning objectives

- Memahami dataset Food 101 dan mengapa kita memakai subset kecil.
- Mengunduh dan mengekstrak file zip dengan Python.
- Mengenali kesalahan umum pada tautan unduhan GitHub.

## Dataset kita

Kita tidak bisa membahas dataset kustom tanpa data. Proyek kita adalah Food Vision Mini, jadi kita butuh gambar makanan. `torchvision.datasets`
punya **Food 101**: 101 kelas makanan dengan 101.000 gambar. Untuk tiap kelas ada 250 gambar uji yang sudah ditinjau manual dan 750 gambar latih.

Kita bisa saja mulai dengan seluruh dataset itu, tetapi untuk berlatih kita memakai **subset yang lebih kecil**:

- Hanya **tiga kelas**: pizza, steak, dan sushi.
- Hanya **10% gambar**: sekitar 75 gambar latih dan sekitar 25 gambar uji per kelas.

Mengapa begitu? Saat memulai proyek machine learning, penting untuk mencoba dalam skala kecil dahulu, lalu memperbesar bila perlu. Tujuannya mempercepat
eksperimen: melatih pada ratusan ribu gambar sejak awal bisa memakan waktu setengah jam sekali jalan. Jika berhasil, kamu bisa memperbesar skalanya.

Subset ini sudah disiapkan dan tersimpan di repositori materi dalam folder `data` sebagai `pizza_steak_sushi.zip`. Skrip pembuatannya (mengambil
data dari Food 101 lalu memotongnya) tersedia di folder `extras` sebagai bacaan tambahan.

## Kodenya

```python
import requests
import zipfile
from pathlib import Path

# Siapkan path ke folder data
data_path = Path("data/")
image_path = data_path / "pizza_steak_sushi"

# Jika folder gambar belum ada, unduh dan siapkan
if image_path.is_dir():
    print(f"{image_path} directory already exists... skipping download")
else:
    print(f"{image_path} does not exist, creating one...")
    image_path.mkdir(parents=True, exist_ok=True)

    # Unduh data pizza, steak, dan sushi
    with open(data_path / "pizza_steak_sushi.zip", "wb") as f:
        request = requests.get("https://github.com/mrdbourke/pytorch-deep-learning/raw/main/data/pizza_steak_sushi.zip")
        print("Downloading pizza, steak, sushi data...")
        f.write(request.content)

    # Ekstrak data
    with zipfile.ZipFile(data_path / "pizza_steak_sushi.zip", "r") as zip_ref:
        print("Unzipping pizza, steak, sushi data...")
        zip_ref.extractall(image_path)
```

Penjelasan:

- `requests` mengambil file dari URL, `zipfile` menangani file zip, dan `pathlib.Path` mengelola path file dan direktori. Folder `data` biasanya
  dipakai untuk menyimpan semua data proyek.
- Jika folder sudah ada, kita tidak mengunduh ulang. Jika belum, kita buat dengan `mkdir(parents=True, exist_ok=True)`
  (induk dibuat jika perlu, tidak error bila sudah ada).
- `open(..., "wb")` membuka file untuk **menulis biner**, lalu isi respons (`request.content`) ditulis ke file itu.
- `ZipFile(..., "r")` membuka zip untuk **membaca**, lalu `extractall` mengekstrak semuanya ke `image_path`.
- Kode ini lebih nyaman daripada mengunduh lalu mengunggah manual, karena sel bisa dijalankan berulang kali dan file langsung masuk ke Colab, bukan komputer lokal.

!!! warning "Pakai tautan `raw`, bukan `blob`"
    Jika muncul error `File is not a zip file`, kemungkinan URL-nya salah. Di GitHub, tautan yang dibagikan dari halaman file biasanya memakai `blob`, yang
    mengembalikan halaman HTML, bukan file aslinya. Gunakan tautan `raw` (salin alamat dari tombol *Download*). Kodenya benar, tetapi data yang diunduh salah.
    Setelah mengganti `blob` menjadi `raw`, hapus folder sebelumnya jika perlu, lalu jalankan ulang.

Setelah berhasil, ada folder `data/pizza_steak_sushi` yang berisi folder `train` dan `test`, masing-masing berisi `pizza`, `steak`, dan `sushi` yang
berisi berkas JPEG.

Langkah ini mirip pada masalah apa pun: kamu punya data di suatu folder (atau di cloud), lalu menulis kode untuk memuatnya dan mengubahnya menjadi
tensor untuk PyTorch.

## Ringkasan

- Food 101 punya 101 kelas. Kita memakai subset: 3 kelas dan 10% gambar.
- Mulailah dari skala kecil, perbesar bila perlu.
- Unduh dengan `requests`, ekstrak dengan `zipfile`, kelola path dengan `pathlib`.
- Gunakan tautan `raw` GitHub, bukan `blob`.
