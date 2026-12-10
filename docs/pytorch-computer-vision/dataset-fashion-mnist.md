# Dataset FashionMNIST

## Learning objectives

- Mengenal dataset FashionMNIST dan asal-usulnya.
- Mengunduh dataset dengan `torchvision.datasets`.
- Memeriksa jumlah sampel, kelas, dan bentuk gambar.

## Mengapa FashionMNIST

Dataset untuk mendemonstrasikan teknik computer vision di bab ini adalah **FashionMNIST**, versi lain dari dataset
**MNIST** asli (*Modified National Institute of Standards and Technology*). MNIST bisa dibilang "Hello World"-nya
machine learning dan computer vision: gambar grayscale berisi angka tulisan tangan. Dataset ini berasal dari 1998 dan
dulu dipakai untuk mencoba mengenali kode pos. Dari sinilah CNN mulai berkembang.

Seiring jaringan saraf makin baik, MNIST menjadi terlalu mudah, sehingga muncul FashionMNIST dari Zalando Research:
gambar grayscale potongan pakaian. Ia sedikit lebih sulit. Para peneliti menganggap MNIST terlalu mudah dan terlalu
sering dipakai untuk mewakili tugas computer vision modern. Meski FashionMNIST juga sudah cukup "terpecahkan", ia tetap
cara yang baik untuk memulai. Tujuan kita sama seperti pembahasan input dan output: mengubah gambar pakaian
menjadi angka, lalu melatih model computer vision untuk mengenali jenis pakaiannya.

## Mengunduh dataset

Kita bisa mengunduhnya dari GitHub, tetapi `torchvision.datasets` menyediakan banyak dataset bawaan. Contohnya ImageNet
(standar emas evaluasi computer vision, berisi jutaan gambar), CIFAR-100 (100 kelas, jadi klasifikasi multiclass 100 kelas),
CIFAR-10 (10 kelas), MNIST, dan FashionMNIST. Di bagian itu juga ada kelas dasar untuk dataset kustom (dibahas nanti). Sarannya,
baca bagian dataset ini beberapa menit tiap dataset.

Parameter `torchvision.datasets.FashionMNIST`:

| Parameter | Arti |
| --- | --- |
| `root` | Folder tujuan unduhan |
| `train` | `True` untuk data latih, `False` untuk data uji. Dataset di `torchvision.datasets` umumnya sudah dibagi begitu |
| `download` | Unduh atau tidak |
| `transform` | Transformasi untuk **data** (gambar). Kita perlu mengubah gambar menjadi tensor |
| `target_transform` | Transformasi untuk **label** (target) |

```python
from torchvision import datasets
from torchvision.transforms import ToTensor

# Data latih
train_data = datasets.FashionMNIST(
    root="data",             # tujuan unduhan
    train=True,              # data latih
    download=True,           # unduh jika belum ada
    transform=ToTensor(),    # ubah gambar menjadi tensor
    target_transform=None    # label dibiarkan apa adanya
)

# Data uji
test_data = datasets.FashionMNIST(
    root="data",
    train=False,             # data uji
    download=True,
    transform=ToTensor(),
    target_transform=None
)
```

`transform=ToTensor()` sama saja dengan `torchvision.transforms.ToTensor()`. Dataset yang diunduh dari `torchvision.datasets`
biasanya sudah diformat agar mudah dipakai dengan PyTorch, tetapi tidak selalu begitu pada dataset kustom milikmu. Nanti
kita akan belajar menyesuaikannya. Yang penting sekarang adalah gambaran alur kerja computer vision.

Setelah dijalankan, muncul folder `data` berisi `FashionMNIST/raw` dengan file gambar dan label latih serta uji
yang sudah diubah ke format yang bisa dipakai.

## Memeriksa data

```python
len(train_data), len(test_data)
```

```text title="Output"
(60000, 10000)
```

Ada 60.000 sampel latih dan 10.000 sampel uji. Kita akan membangun model yang mencari pola pada data latih lalu memakai pola
itu untuk memprediksi data uji.

Sampel latih pertama:

```python
image, label = train_data[0]
image, label
```

Hasilnya `image` berupa tensor yang berisi banyak angka (itu pekerjaan `ToTensor`), dan `label` berupa bilangan bulat,
`9`.

!!! note "Apa yang dilakukan `ToTensor`"
    `ToTensor` mengubah gambar PIL atau array NumPy dengan nilai piksel 0 sampai 255 menjadi `torch.FloatTensor` dengan nilai
    **0 sampai 1**. Jaringan saraf lebih menyukai nilai antara 0 dan 1. Bentuknya menjadi **`[color channels, height, width]`**
    (color channels first). Beberapa pustaka machine learning lain lebih suka tinggi, lebar, lalu kanal warna.

## Kelas

```python
class_names = train_data.classes
class_names
```

```text title="Output"
['T-shirt/top',
 'Trouser',
 'Pullover',
 'Dress',
 'Coat',
 'Sandal',
 'Shirt',
 'Sneaker',
 'Bag',
 'Ankle boot']
```

Label `9` berarti `Ankle boot`. Cara lain, `train_data.class_to_idx` memberi kamus dari nama kelas ke indeksnya:

```python
train_data.class_to_idx
```

```text title="Output"
{'T-shirt/top': 0,
 'Trouser': 1,
 'Pullover': 2,
 'Dress': 3,
 'Coat': 4,
 'Sandal': 5,
 'Shirt': 6,
 'Sneaker': 7,
 'Bag': 8,
 'Ankle boot': 9}
```

Jika model memprediksi kelas 9, kita bisa mengubahnya menjadi `Ankle boot` dengan atribut ini. Atribut lain bisa dilihat
dengan menekan tab setelah `train_data.`, misalnya `train_data.data` (gambar) dan `train_data.targets` (seluruh label
dalam satu tensor panjang).

## Bentuk gambar

```python
print(f"Image shape: {image.shape}")
print(f"Image label: {class_names[label]}")
```

```text title="Output"
Image shape: torch.Size([1, 28, 28])
Image label: Ankle boot
```

Label hanyalah bilangan bulat sehingga tidak punya `shape`. Bentuk gambar adalah **`[1, 28, 28]`**:
color channels, tinggi, lalu lebar. Mengetahui bentuk input dan output data bagian dari "menjadi satu dengan data".

Mengapa hanya **satu** kanal warna? Karena gambarnya hitam-putih (*grayscale*). Nilai piksel 0 berarti hitam, dan makin
besar nilainya makin putih (nilai 1 putih murni, nilai kecil seperti 0,001 putih yang sangat samar). Gambar berwarna punya
**tiga** kanal (merah, hijau, biru), sedangkan grayscale hanya satu.

Kita sudah cukup melihat gambar sebagai angka. Sub-bab berikutnya memvisualisasikannya sebagai gambar.

## Ringkasan

- FashionMNIST adalah dataset gambar grayscale 10 jenis pakaian, turunan dari MNIST.
- `torchvision.datasets.FashionMNIST` mengunduh data latih (60.000) dan data uji (10.000).
- `ToTensor` mengubah gambar menjadi tensor `[C, H, W]` dengan nilai 0 sampai 1.
- Bentuk satu gambar: `[1, 28, 28]`. Kelasnya 10, dan label 9 adalah `Ankle boot`.
