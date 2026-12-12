# Mengunduh Data

## Learning objectives

- Mengunduh data pizza, steak, dan sushi.
- Menyiapkan path folder latih dan uji.

## Kenapa data yang sama?

Paper ViT melaporkan hasil yang sangat baik dibanding CNN terbaik saat itu, dengan sumber daya pre-training yang jauh lebih sedikit. Kalau kamu sedang mengerjakan masalah computer vision, wajar ingin mencobanya.

Supaya perbandingannya adil, kita pakai **data yang sama** seperti model-model sebelumnya. Ibaratnya membandingkan apel dengan apel: kalau datanya berbeda, kita tidak tahu apakah perbedaan hasil berasal dari model atau dari data.

## Mengunduh

Fungsi `download_data` sudah kita buat di bab PyTorch Experiment Tracking. Ia mengunduh berkas zip lalu mengekstraknya.

```python
image_path = download_data(
    source="https://github.com/mrdbourke/pytorch-deep-learning/raw/main/data/pizza_steak_sushi.zip",
    destination="pizza_steak_sushi")
image_path
```

- `source` adalah alamat berkas yang diunduh.
- `destination` adalah nama folder tujuan.
- Nilai kembaliannya adalah **path** ke folder data.

Struktur foldernya kurang lebih:

```text
pizza_steak_sushi/
├── train/
│   ├── pizza/
│   ├── steak/
│   └── sushi/
└── test/
    ├── pizza/
    ├── steak/
    └── sushi/
```

Nama subfolder menjadi nama kelas. Format inilah yang diharapkan `ImageFolder`.

## Path latih dan uji

```python
train_dir = image_path / "train"
test_dir = image_path / "test"
```

Data **latih** (*train*) dipakai model untuk belajar. Data **uji** (*test*) tidak pernah dipakai belajar, sehingga bisa mengukur kemampuan model pada gambar baru.

## Latihan

Ubah kedua folder ini menjadi DataLoader dengan `data_setup.create_dataloaders`.

## Ringkasan

- Data pizza, steak, sushi dipakai lagi agar perbandingan antarmodel adil.
- `train_dir` dan `test_dir` menunjuk ke folder latih dan uji.
