# DataLoader Manual

## Learning objectives

- Mengulang cara membuat DataLoader dengan transformasi manual.
- Memakai `data_setup.create_dataloaders` dari skrip going modular.

Dari bab sebelumnya kita tahu ada dua cara membuat transformasi di `torchvision` 0.13 ke atas: **manual** dan **otomatis** (tergantung weights model). Kita ulang keduanya untuk latihan, mulai dari yang manual.

Tujuan transformasi: memastikan data kustom diformat dengan cara yang **dapat direproduksi** dan **sesuai untuk model pre-trained**. Jika data kustom tidak diformat mirip data latih model aslinya
(baik model computer vision maupun NLP), performa bisa menurun.

## Direktori

```python
# Direktori latih dan uji
train_dir = image_path / "train"
test_dir = image_path / "test"
train_dir, test_dir
```

## Normalisasi ImageNet

Banyak model pre-trained dilatih pada ImageNet, sehingga mengharapkan gambar yang dinormalisasi dengan cara yang sama (dokumentasi `torchvision` menyebutkannya; detailnya bisa berbeda antar versi,
tetapi prinsipnya sama):

```python
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
```

Normalisasi ini membuat distribusi gambar (rata-rata dan standar deviasi) sama dengan distribusi ImageNet.

## Pipeline transformasi manual

```python
from torchvision import transforms

manual_transforms = transforms.Compose([
    transforms.Resize((224, 224)),   # tinggi dan lebar minimal 224
    transforms.ToTensor(),           # skala nilai ke rentang 0 sampai 1
    normalize                        # samakan dengan distribusi ImageNet
])
print(f"Manually created transforms: {manual_transforms}")
```

Kelebihan cara manual adalah fleksibilitas: kita bisa menambahkan transformasi lain, misalnya augmentasi. Kelemahannya, risiko salah mentransformasi gambar jika dibuat sendiri.

## Membuat DataLoader

Di sinilah manfaat memakai ulang kode: `data_setup.create_dataloaders` membuat dataset dengan `ImageFolder` lalu mengembalikan DataLoader latih dan uji.

```python
train_dataloader, test_dataloader, class_names = data_setup.create_dataloaders(
    train_dir=train_dir,
    test_dir=test_dir,
    transform=manual_transforms,
    batch_size=32)

train_dataloader, test_dataloader, class_names
```

`class_names` berisi `['pizza', 'steak', 'sushi']`.

!!! tip "Peningkatan"
    Fungsi ini memakai satu transformasi untuk data latih dan uji. Bisa ditingkatkan dengan menerima `test_transform` terpisah bila ingin transformasi berbeda untuk tiap split.

**Tantangan:** lakukan hal yang sama dengan transformasi yang dibuat otomatis (sub-bab berikutnya).

## Ringkasan

- Data kustom harus diformat sama seperti data latih model pre-trained.
- Transformasi manual: `Resize`, `ToTensor`, `Normalize` (nilai ImageNet).
- `data_setup.create_dataloaders` menghasilkan DataLoader latih, uji, dan `class_names`.
