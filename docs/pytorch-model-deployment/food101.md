# Dataset Food101

## Learning objectives

- Mengunduh Food101 dari `torchvision.datasets`.

## Isi Food101

| Bagian | Per kelas | Total (101 kelas) |
|---|---|---|
| Training | 750 | 75.750 |
| Test | 250 | 25.250 |
| Keseluruhan | 1.000 | 101.000 |

## Mengunduh

```python
from torchvision import datasets
from pathlib import Path

data_dir = Path("data")

train_data = datasets.Food101(root=data_dir,
                              split="train",
                              transform=food101_train_transforms,  # dengan augmentasi
                              download=True)

test_data = datasets.Food101(root=data_dir,
                             split="test",
                             transform=effnetb2_transforms,        # tanpa augmentasi
                             download=True)
```

| Argumen | Arti |
|---|---|
| `root` | Folder penyimpanan |
| `split` | Bagian yang diambil: `"train"` atau `"test"` |
| `transform` | Pengolahan gambar |
| `download` | Unduh bila belum ada |

!!! warning "Unduhan besar"
    Di Colab, mengunduh dan mengekstraknya butuh sekitar 5 sampai 7 menit.

## Nama kelas

```python
food101_class_names = train_data.classes
food101_class_names[:10]
```

Daftarnya berurutan abjad, dimulai dari `apple_pie`, `baby_back_ribs`, `baklava`, dan seterusnya.

`torchvision.datasets` menyediakan banyak dataset lain (misalnya Flowers102 untuk klasifikasi bunga) yang bisa dipakai berlatih dengan cara yang sama.

## Ringkasan

- 75.750 gambar training dan 25.250 gambar test.
- `train_data.classes` memberi nama ke-101 kelas.
