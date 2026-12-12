# DataLoader Eksperimen

## Learning objectives

- Menyiapkan path latih dan uji untuk kedua dataset.
- Membuat DataLoader latih 10% dan 20% serta satu DataLoader uji.

Karena memakai model pre-trained (EfficientNet_B0 dan B2, yang dilatih pada ImageNet), data kustom harus diformat sama dengan data latih modelnya: ukuran 224 × 224, nilai tensor
antara 0 dan 1 (berlaku untuk semua jenis data, bukan hanya gambar), dan dinormalisasi dengan distribusi ImageNet.

## Path

```python
train_dir_10_percent = data_10_percent_path / "train"
train_dir_20_percent = data_20_percent_path / "train"

# Hanya satu direktori uji, dipakai semua eksperimen
test_dir = data_10_percent_path / "test"

train_dir_10_percent, train_dir_20_percent, test_dir
```

Satu direktori uji dipakai bersama agar evaluasi konsisten. Jika data uji berubah-ubah, kita tidak tahu pengaturan mana yang memberi manfaat.

## Transformasi

Kedua model memakai pipeline transformasi yang sama. Kita pakai yang manual agar konsisten:

```python
from torchvision import transforms

normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])

simple_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    normalize,
])
```

## DataLoader

```python
BATCH_SIZE = 32

# DataLoader latih 10% dan uji
train_dataloader_10_percent, test_dataloader, class_names = data_setup.create_dataloaders(
    train_dir=train_dir_10_percent,
    test_dir=test_dir,
    transform=simple_transform,
    batch_size=BATCH_SIZE)

# DataLoader latih 20% (DataLoader uji sama saja, jadi diabaikan dengan _)
train_dataloader_20_percent, _, _ = data_setup.create_dataloaders(
    train_dir=train_dir_20_percent,
    test_dir=test_dir,
    transform=simple_transform,
    batch_size=BATCH_SIZE)
```

Periksa jumlah batch:

```python
print(f"Number of batches of size {BATCH_SIZE} in 10 percent training data: {len(train_dataloader_10_percent)}")
print(f"Number of batches of size {BATCH_SIZE} in 20 percent training data: {len(train_dataloader_20_percent)}")
print(f"Number of batches of size {BATCH_SIZE} in test data: {len(test_dataloader)} (all experiments will use the same test set)")
print(f"Number of classes: {len(class_names)}, class names: {class_names}")
```

```text title="Output"
Number of batches of size 32 in 10 percent training data: 8
Number of batches of size 32 in 20 percent training data: 15
Number of batches of size 32 in test data: 3 (all experiments will use the same test set)
Number of classes: 3, class names: ['pizza', 'steak', 'sushi']
```

Jumlah batch pada data 20% hampir dua kali lipat data 10%. Tidak persis dua kali karena 32 belum tentu habis membagi jumlah sampel.

**Tantangan:** buat dua fungsi yang mengembalikan feature extractor EfficientNet_B0 dan EfficientNet_B2. Fungsi dipakai agar tiap eksperimen memulai dari **instance model baru**, bukan model yang sudah dilatih
pada eksperimen sebelumnya.

## Ringkasan

- Data latih ada dua (10% dan 20%), data uji hanya satu untuk semua eksperimen.
- Transformasi manual: resize 224 × 224, `ToTensor`, normalisasi ImageNet.
- Data 10% menghasilkan 8 batch, data 20% menghasilkan 15 batch, dan data uji 3 batch.
