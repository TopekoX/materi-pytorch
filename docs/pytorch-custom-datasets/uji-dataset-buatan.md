# Menguji Dataset Buatan

## Learning objectives

- Membuat transformasi latih dan uji untuk dataset buatan sendiri.
- Membuat instance `ImageFolderCustom` dan memeriksa atributnya.
- Membandingkan hasilnya dengan `ImageFolder` bawaan.

Kita sudah punya kelas `ImageFolderCustom` yang meniru fungsi `ImageFolder`. Saatnya mengujinya pada data kita.

## Transformasi latih dan uji

```python
from torchvision import transforms

# Transformasi untuk data latih (dengan augmentasi sederhana)
train_transforms = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor()
])

# Transformasi untuk data uji (tanpa augmentasi)
test_transforms = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])
```

Gambar dibuka dengan `Image.open` sebagai gambar PIL, lalu `ToTensor` dari `torchvision.transforms` mengubahnya menjadi tensor. Pembalikan acak tidak wajib, tetapi
kita pakai untuk melihat apakah berfungsi.

Pada data uji kita **tidak** melakukan augmentasi data. Biasanya data uji tidak dimanipulasi orientasi, bentuk, atau ukurannya; ia cukup diubah menjadi tensor.

## Membuat instance

```python
train_data_custom = ImageFolderCustom(targ_dir=train_dir,
                                      transform=train_transforms)
test_data_custom = ImageFolderCustom(targ_dir=test_dir,
                                     transform=test_transforms)
train_data_custom, test_data_custom
```

Kita tidak memakai `target_transform`, karena label sudah diubah oleh fungsi bantu. Menampilkan objeknya hanya memperlihatkan nama kelas, tidak sekaya
informasi `ImageFolder`, tetapi kita masih bisa memeriksanya.

## Memeriksa

Pertama, panjang dataset buatan dan dataset asli (yang dibuat dengan `ImageFolder`):

```python
len(train_data), len(train_data_custom)
len(test_data), len(test_data_custom)
```

```text title="Output"
(225, 225)
(75, 75)
```

Panjangnya sama, sesuai harapan, karena `__len__` yang kita timpa bekerja. Lalu atributnya:

```python
train_data_custom.classes
train_data_custom.class_to_idx
```

```text title="Output"
['pizza', 'steak', 'sushi']
{'pizza': 0, 'steak': 1, 'sushi': 2}
```

Atribut seperti `classes`, `class_to_idx`, `load_image`, `paths`, dan `transform` semuanya berasal dari kode kelas yang kita tulis.

## Memeriksa kesetaraan

```python
print(train_data_custom.classes == train_data.classes)
print(test_data_custom.classes == test_data.classes)
```

```text title="Output"
True
True
```

Selamat, kita sudah meniru fungsi utama kelas `ImageFolder`. Boleh juga mencoba membandingkan atribut lainnya.

Intinya: untuk data apa pun, kamu bisa mewarisi kelas dasar `Dataset`, lalu menulis fungsi atau kelas yang berinteraksi dengan data itu (di sini, memuat gambar). Selama kamu
menimpa `__len__` dan `__getitem__` dan mengembalikan nilai yang sesuai, kamu bisa membuat fungsi pemuat dataset sendiri.

Sejauh ini, kita membandingkan secara analitis. Berikutnya kita visualisasikan.

## Ringkasan

- Transformasi latih boleh memakai augmentasi, transformasi uji cukup mengubah ukuran dan menjadikannya tensor.
- Dataset buatan memberi panjang dan atribut (`classes`, `class_to_idx`) yang sama dengan `ImageFolder`.
- Dengan menimpa `__len__` dan `__getitem__`, kamu bisa membuat pemuat dataset untuk data apa pun.
