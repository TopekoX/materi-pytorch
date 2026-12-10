# Transformasi Manual

## Learning objectives

- Memahami bahwa data harus ditransformasi sama seperti data latih model pre-trained.
- Membuat transformasi manual dengan `Resize`, `ToTensor`, dan `Normalize`.
- Membuat DataLoader dengan transformasi tersebut.

Kita punya gambar di folder dan ingin menjadikannya DataLoader. Fungsi `data_setup.create_dataloaders` dari bab Going Modular menerima direktori latih, direktori uji, dan sebuah transformasi.
Untuk model pre-trained ada satu hal yang harus diperhatikan: **transformasi**.

> Saat memakai model pre-trained, data yang dilewatkan (termasuk data kustommu) harus ditransformasi **dengan cara yang sama** seperti data tempat model itu dilatih.

Ada dua cara (di `torchvision` 0.13 ke atas):

1. **Manual**: kita sendiri menentukan transformasinya.
2. **Otomatis**: transformasi ditentukan oleh model yang dipilih (dibahas di sub-bab berikutnya; hanya tersedia di versi 0.13 ke atas).

`torchvision.models` berisi model-model pre-trained yang siap dipakai untuk transfer learning.

## Apa yang diharapkan model

Dokumentasi `torchvision.models` menyatakan bahwa semua model pre-trained mengharapkan gambar input yang dinormalisasi dengan cara yang sama:

- mini-batch gambar RGB tiga kanal dengan bentuk `(3, H, W)`, dengan `H` dan `W` minimal 224;
- nilai piksel berada pada rentang 0 sampai 1 (dengan `ToTensor`);
- dinormalisasi dengan `mean = [0.485, 0.456, 0.406]` dan `std = [0.229, 0.224, 0.225]`.

Nilai `mean` dan `std` itu dihitung dari dataset ImageNet (satu nilai per kanal merah, hijau, biru). Dengan menormalisasi gambar kita seperti itu, distribusi datanya sama dengan data
tempat model dilatih. Prinsip ini berlaku untuk masalah apa pun (gambar, teks, atau audio): data masukan harus diformat sama dengan data latih model pre-trained.

(Dokumentasi versi lama menuliskan ketentuan ini secara eksplisit; dokumentasi versi baru mengarahkan ke cara otomatis. Kamu akan menemui kedua versi pada kode di internet.)

## Transformasi manual

```python
from torchvision import transforms

manual_transforms = transforms.Compose([
    transforms.Resize((224, 224)),            # 1. ubah ukuran menjadi 224x224
    transforms.ToTensor(),                    # 2. nilai piksel ke rentang 0-1
    transforms.Normalize(mean=[0.485, 0.456, 0.406],   # 3. samakan distribusi dengan ImageNet
                         std=[0.229, 0.224, 0.225])
])
```

Ukuran `(224, 224)` bisa diubah menyesuaikan model; jika modelmu mengharapkan 300 × 300, ubah saja. Kelebihan cara manual adalah **fleksibilitas**: kamu bebas menyusun pipeline sesukamu.
Kekurangannya: jika ada kesalahan dan datamu tidak ditransformasi sama seperti data model pre-trained, kinerjanya bisa menurun.

## Membuat DataLoader

```python
train_dataloader, test_dataloader, class_names = data_setup.create_dataloaders(
    train_dir=train_dir,
    test_dir=test_dir,
    transform=manual_transforms,
    batch_size=32
)

train_dataloader, test_dataloader, class_names
```

Fungsi dari skrip kita dipakai ulang. Transformasi berjalan di balik layar saat gambar dimuat. `class_names` berisi `['pizza', 'steak', 'sushi']`.

Selanjutnya kita lihat cara kedua: transformasi yang dibuat otomatis.

## Ringkasan

- Data kustom harus ditransformasi sama seperti data latih model pre-trained.
- Transformasi manual: `Resize((224, 224))`, `ToTensor()`, `Normalize(mean, std)` dengan statistik ImageNet.
- `create_dataloaders` dari `data_setup.py` menerima transformasi tersebut.
