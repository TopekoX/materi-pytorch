# Data dengan Augmentasi

## Learning objectives

- Membuat transformasi latih dengan `TrivialAugmentWide` dan transformasi uji sederhana.
- Membuat dataset dan DataLoader untuk eksperimen dengan augmentasi.
- Memahami alasan tidak mengaugmentasi data uji.

Kita lanjutkan alur kerja PyTorch: mencoba satu model, lalu model lain. Kali ini kita memakai **model yang sama** seperti sebelumnya, tetapi dengan **data augmentation** pada data latih.
Augmentasi adalah salah satu cara mengurangi overfitting. Eksperimen ini mungkin bukan yang paling ideal untuk saat ini, karena `model_0` tampaknya *underfitting*. Tetapi itulah gunanya
eksperimen: mencoba dan melihat.

Data augmentation adalah memanipulasi gambar untuk meningkatkan keragaman data latih **tanpa mengumpulkan data baru**. Misalnya foto pizza, sushi, dan steak diputar acak 30 derajat. Itu
memaksa model mempelajari pola yang (diharapkan) lebih bisa digeneralisasi. Tentu tidak selalu berhasil.

## Transformasi

```python
from torchvision import transforms

# Transformasi latih dengan TrivialAugment
train_transform_trivial = transforms.Compose([
    transforms.Resize(size=(64, 64)),
    transforms.TrivialAugmentWide(num_magnitude_bins=31),
    transforms.ToTensor()
])

# Transformasi uji sederhana (tanpa augmentasi)
test_transform_simple = transforms.Compose([
    transforms.Resize(size=(64, 64)),
    transforms.ToTensor()
])
```

- Ukuran gambar 64 × 64, sama seperti sebelumnya.
- `TrivialAugmentWide(num_magnitude_bins=31)` (31 adalah nilai bawaan): augmentasi acak diterapkan pada tiap gambar dengan intensitas 0 sampai 31 yang juga dipilih acak. Jika
  diturunkan menjadi 5, batas atas intensitasnya lebih kecil. Ini yang dipakai tim PyTorch untuk melatih model visi SOTA mereka.
- Data uji **tidak** diaugmentasi. Kita hanya mengevaluasi model pada data uji, bukan membuat model belajar pola di sana. Karena itu augmentasi difokuskan pada data latih.

## Dataset dan DataLoader

```python
import os
from torchvision import datasets
from torch.utils.data import DataLoader

# Buat dataset
train_data_augmented = datasets.ImageFolder(root=train_dir,
                                            transform=train_transform_trivial)
test_data_simple = datasets.ImageFolder(root=test_dir,
                                        transform=test_transform_simple)

# Ubah menjadi DataLoader
BATCH_SIZE = 32
NUM_WORKERS = os.cpu_count()   # satu worker per CPU

torch.manual_seed(42)
train_dataloader_augmented = DataLoader(train_data_augmented,
                                        batch_size=BATCH_SIZE,
                                        shuffle=True,
                                        num_workers=NUM_WORKERS)

test_dataloader_simple = DataLoader(test_data_simple,
                                    batch_size=BATCH_SIZE,
                                    shuffle=False,
                                    num_workers=NUM_WORKERS)
```

- Kita memakai `ImageFolder` bawaan (bukan kelas buatan sendiri). Nama variabelnya jelas (`train_data_augmented`) karena ada beberapa variabel serupa di notebook ini.
- Data latih diacak (`shuffle=True`), data uji tidak.
- Seed diatur karena data latih diacak.

Ini sangat mirip DataLoader sebelumnya. Satu-satunya perbedaan eksperimen ini: **data augmentation**, yaitu `TrivialAugmentWide`.

Berikutnya, kita buat dan latih `model_1` dengan data ini. Kamu bisa mencobanya sendiri dulu memakai kelas `TinyVGG` dan fungsi `train`.

## Ringkasan

- Eksperimen kedua memakai model yang sama, tetapi data latih diaugmentasi dengan `TrivialAugmentWide`.
- Data uji hanya diubah ukurannya dan menjadi tensor.
- Buat `train_data_augmented` dan `train_dataloader_augmented` dengan `ImageFolder` dan `DataLoader`.
