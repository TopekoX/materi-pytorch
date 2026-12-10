# Data untuk Model 0

## Learning objectives

- Menyiapkan transformasi sederhana tanpa augmentasi.
- Memuat data dengan `ImageFolder` dan membuat `DataLoader`.
- Memahami rencana eksperimen dengan dan tanpa augmentasi.

Sekarang kita bangun model visi komputer pertama untuk dataset kustom kita. Kita memakai arsitektur **TinyVGG** dari bab Computer Vision.

## Model 0: baseline tanpa augmentasi

Eksperimen pertama adalah **baseline** (Model 0) yang dilatih **tanpa data augmentation**. Jadi bukan `TrivialAugment` yang dipakai tim PyTorch untuk melatih model SOTA,
tetapi transformasi sederhana. Nanti kita coba model lain **dengan** augmentasi untuk melihat apakah ia membantu.

Arsitekturnya sama seperti di CNN Explainer: masukan berukuran 64 × 64 × 3 melewati beberapa layer konvolusi, ReLU, dan max pool, lalu layer output yang cocok dengan jumlah kelas.
Bedanya, di CNN Explainer ada 10 kelas, sedangkan data kita punya 3 kelas: pizza, steak, dan sushi.

## Transformasi sederhana

```python
from torchvision import transforms

simple_transform = transforms.Compose([
    transforms.Resize((64, 64)),   # samakan dengan ukuran TinyVGG di CNN Explainer
    transforms.ToTensor()          # nilai tensor di antara 0 dan 1
])
```

Gambar diubah ukurannya menjadi 64 × 64 lalu dikonversi menjadi tensor, dengan nilai di antara 0 dan 1.

## Memuat dan mengubah data

Kita memakai kembali opsi 1 (`ImageFolder`). Variabel yang sudah ada sebenarnya bisa dipakai, tetapi kita buat ulang untuk berlatih. Kita namakan `..._simple` karena
nanti ada data dengan augmentasi.

```python
import os
from torchvision import datasets
from torch.utils.data import DataLoader

# 1. Muat dan ubah data
train_data_simple = datasets.ImageFolder(root=train_dir,
                                         transform=simple_transform)
test_data_simple = datasets.ImageFolder(root=test_dir,
                                        transform=simple_transform)

# 2. Ubah menjadi DataLoader
BATCH_SIZE = 32
NUM_WORKERS = os.cpu_count()  # jumlah core CPU untuk memuat data

train_dataloader_simple = DataLoader(train_data_simple,
                                     batch_size=BATCH_SIZE,
                                     shuffle=True,
                                     num_workers=NUM_WORKERS)

test_dataloader_simple = DataLoader(test_data_simple,
                                    batch_size=BATCH_SIZE,
                                    shuffle=False,
                                    num_workers=NUM_WORKERS)
```

- Transformasi yang sama dipakai pada data latih dan data uji.
- `BATCH_SIZE = 32` untuk model pertama.
- `NUM_WORKERS = os.cpu_count()`: jumlah core CPU yang dipakai untuk memuat data. Di Colab biasanya 2.
- Data latih diacak (`shuffle=True`), data uji tidak.

Perhatikan betapa cepatnya data bisa dimuat bila formatnya benar. Kita menghabiskan banyak waktu pada langkah-langkah sebelumnya, tetapi ringkasnya hanya: buat transformasi,
muat dan ubah data, lalu buat DataLoader.

Sekarang data siap dipakai dengan model. Berikutnya kita bangun arsitektur TinyVGG. Kamu juga bisa mencobanya sendiri lebih dulu, dengan merujuk model yang sudah kita bangun di bab Computer Vision.

## Ringkasan

- Model 0 adalah baseline tanpa augmentasi, memakai arsitektur TinyVGG.
- Transformasi sederhana: `Resize((64, 64))` dan `ToTensor()`.
- Muat dengan `ImageFolder`, lalu `DataLoader` (batch 32, acak data latih saja).
