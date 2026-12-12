# Model Pre-trained

## Learning objectives

- Mengetahui cara lama (`pretrained=True`) dan cara baru (`weights=`) membuat model pre-trained.
- Membekukan layer dasar dan mengganti classifier head.
- Memeriksa ringkasan model dengan `torchinfo`.

## Cara lama dan cara baru

Sebelum `torchvision` 0.13, model pre-trained dibuat seperti ini:

```python
model = torchvision.models.efficientnet_b0(pretrained=True).to(device)
```

Kode ini masih bisa berjalan, tetapi menampilkan peringatan: parameter `pretrained` **deprecated** sejak 0.13 dan akan dihapus di 0.15, gunakan `weights`. Ini perubahan besar dalam cara
model pre-trained dibuat, jadi kamu mungkin masih menemuinya di kode lama.

Cara baru:

```python
weights = torchvision.models.EfficientNet_B0_Weights.DEFAULT   # DEFAULT = terbaik yang tersedia
model = torchvision.models.efficientnet_b0(weights=weights).to(device)
```

Pastikan nama parameternya `weights` (bukan `weight`). Beberapa model punya lebih dari satu jenis weights; lihat dokumentasi. Selain `torchvision`, model pre-trained juga bisa diambil dari tempat lain, misalnya Hugging Face Hub.

## Membekukan layer dasar

![EfficientNet sebagai feature extractor](../assets/images/efficientnet-feature-extractor.svg)

Pada gambar di atas, sebagian besar layer tidak bisa diubah (beku) dan hanya layer terakhir yang dilatih; layer terakhir itu juga kita sesuaikan dengan masalah kita. PyTorch melacak gradien parameter lewat atribut `requires_grad`. Dengan menjadikannya `False`, parameter tersebut dibekukan dan tidak diperbarui saat training:

```python
for param in model.features.parameters():
    param.requires_grad = False
```

Yang kita bekukan adalah bagian `features` (layer-layer yang sudah mempelajari pola dari ImageNet), bukan seluruh model.

## Mengganti classifier head

Cek bagian `model.classifier`. Nama bagian ini bisa berbeda di model lain, tetapi prinsipnya sama: **sesuaikan layer keluaran dengan masalahmu**. Di sini keluarannya dari 1000 kelas menjadi 3:

```python
set_seeds()   # layer linear baru diinisialisasi acak

model.classifier = nn.Sequential(
    nn.Dropout(p=0.2, inplace=True),
    nn.Linear(in_features=1280,           # ukuran feature vector EfficientNet_B0
              out_features=len(class_names))  # 3 kelas
).to(device)
```

Jika punya sepuluh kelas, `out_features` bernilai 10.

## Ringkasan dengan torchinfo

```python
from torchinfo import summary

summary(model,
        input_size=(32, 3, 224, 224),   # batch 32, 3 kanal warna, 224x224
        verbose=0,
        col_names=["input_size", "output_size", "num_params", "trainable"],
        col_width=20,
        row_settings=["var_names"])
```

Ringkasan menampilkan bentuk masukan dan keluaran tiap layer (penting diperiksa pada model deep learning), jumlah parameter, dan apakah layer itu trainable. Seluruh layer dasar kini beku,
hanya classifier yang trainable, dengan sedikit di bawah 4.000 parameter trainable (1280 × 3 bobot ditambah 3 bias = 3.843). Training seharusnya cepat karena perhitungan gradien jauh berkurang.

**Tantangan:** pelajari cara memakai TensorBoard dengan PyTorch (cari tutorial `SummaryWriter` di dokumentasi PyTorch).

## Ringkasan

- Cara baru: `efficientnet_b0(weights=weights)`; `pretrained=True` sudah deprecated.
- Bekukan `model.features` dengan `requires_grad = False`, ganti `model.classifier` ke jumlah kelasmu.
- `torchinfo.summary` membantu memeriksa bentuk dan parameter trainable.
