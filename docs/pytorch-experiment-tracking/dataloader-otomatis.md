# DataLoader Otomatis

## Learning objectives

- Membuat transformasi otomatis dari weights model pre-trained.
- Membandingkannya dengan transformasi manual.

Prinsipnya sama: data kustom harus berformat sama dengan data tempat model pre-trained dilatih, agar performa terbaik. Di `torchvision` 0.13 ke atas, dokumentasi
**Models and pre-trained weights** (multi-weight API) menunjukkan cara membuat transformasi langsung dari weights modelnya. Bagian dokumentasi ini layak dibaca karena sangat berguna untuk transfer learning.

## Mengambil weights dan transformasinya

Kita memakai **EfficientNet_B0** karena hasilnya sudah baik di bab sebelumnya dan menawarkan keseimbangan yang baik antara akurasi dan jumlah parameter.

```python
import torchvision

# Weights pre-trained; DEFAULT = yang terbaik yang tersedia
weights = torchvision.models.EfficientNet_B0_Weights.DEFAULT

# Transformasi yang dipakai untuk menghasilkan weights tersebut
automatic_transforms = weights.transforms()
print(f"Automatically created transforms: {automatic_transforms}")
```

Perhatikan huruf besar-kecil nama weights (`EfficientNet_B0_Weights`); salah ketik akan menyebabkan error. `DEFAULT` berarti weights terbaik yang tersedia. Keuntungan multi-weight API:
jika PyTorch melatih ulang model dengan resep yang lebih baik, kita otomatis memakai versi terbaru weights.

## DataLoader

```python
train_dataloader, test_dataloader, class_names = data_setup.create_dataloaders(
    train_dir=train_dir,
    test_dir=test_dir,
    transform=automatic_transforms,
    batch_size=32)

train_dataloader, test_dataloader, class_names
```

Transformasi otomatis pada dasarnya sama dengan yang kita buat manual. Bedanya:

- **Manual**: lebih fleksibel, tetapi kita harus memastikan tidak terlalu berbeda dari model pre-trained.
- **Otomatis**: dijamin sama dengan yang dipakai saat melatih weights tersebut.

**Tantangan:** buat model pre-trained, bekukan layer dasarnya, dan ganti classifier head sesuai masalah kita.

## Ringkasan

- `weights.transforms()` membuat transformasi sesuai weights (`torchvision` 0.13+).
- Pakai `weights=...DEFAULT` untuk weights terbaik.
- Hasilnya setara dengan transformasi manual; otomatis lebih aman, manual lebih fleksibel.
