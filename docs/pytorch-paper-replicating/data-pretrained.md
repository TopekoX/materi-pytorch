# Data untuk ViT Pre-trained

## Learning objectives

- Menyiapkan data dengan transformasi milik weights pre-trained.

## Aturan penting

Data untuk model pre-trained harus diformat **sama seperti data saat model itu dilatih**. Model sudah "terbiasa" dengan ukuran dan sebaran nilai tertentu; kalau diberi format lain, performanya bisa turun.

## Ambil transformasinya dari weights

Tidak perlu menebak, weights menyimpan transformasinya sendiri:

```python
pretrained_vit_transforms = pretrained_vit_weights.transforms()
print(pretrained_vit_transforms)
```

Isinya mencakup:

| Pengaturan | Kegunaan |
|---|---|
| `resize_size` | Mengubah ukuran gambar |
| `crop_size` 224 | Memotong bagian tengah seukuran input model |
| `mean`, `std` | Normalisasi nilai piksel seperti data ImageNet |

Bandingkan dengan `manual_transforms` kita yang hanya `Resize` dan `ToTensor`.

## Buat DataLoader baru

```python
train_dataloader_pretrained, test_dataloader_pretrained, class_names = data_setup.create_dataloaders(
    train_dir=train_dir,
    test_dir=test_dir,
    transform=pretrained_vit_transforms,
    batch_size=32)
```

Nama variabelnya diberi akhiran `_pretrained` agar tidak tertukar dengan DataLoader lama.

Batch size sebenarnya bisa dinaikkan: yang diperbarui hanya sekitar 2.300 parameter, bukan 85 juta, sehingga kebutuhan memori dan komputasi lebih kecil. Ini bisa jadi bahan percobaan.

## Latihan

Latih model pre-trained ini dengan DataLoader baru.

## Ringkasan

- Gunakan `weights.transforms()` agar format data sesuai dengan model.
