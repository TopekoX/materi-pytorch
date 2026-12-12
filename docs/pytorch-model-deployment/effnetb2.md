# Model EffNetB2

## Learning objectives

- Menyiapkan EfficientNet-B2 pre-trained.
- Menjadikannya feature extractor untuk tiga kelas.

## Feature extractor

**Feature extractor** adalah salah satu bentuk **transfer learning**: kita mengambil pola yang sudah dipelajari sebuah model, **membekukan** lapisan dasarnya (*base layers*),
lalu mengganti dan melatih hanya lapisan keluarannya (*head*) sesuai masalah kita.

Pertanyaan yang baik di awal proyek deep learning: **apakah sudah ada model untuk masalah yang mirip?**

## Weights, transform, dan model

```python
# 1. Weights pre-trained terbaik
effnetb2_weights = torchvision.models.EfficientNet_B2_Weights.DEFAULT
# 2. Transform yang cocok dengan weights itu
effnetb2_transforms = effnetb2_weights.transforms()
# 3. Model pre-trained
effnetb2 = torchvision.models.efficientnet_b2(weights=effnetb2_weights)
# 4. Bekukan semua parameter
for param in effnetb2.parameters():
    param.requires_grad = False
```

- `DEFAULT` berarti weights terbaik yang tersedia. Cara penulisan ini butuh torchvision 0.13+.
- `transforms()` penting: data kita harus diolah **sama persis** seperti data yang dipakai saat model pre-trained dilatih, kalau tidak hasilnya bisa kurang baik.
- `requires_grad = False` membuat gradien parameter tidak dihitung, sehingga parameternya tidak berubah saat training.

## Mengganti classifier

Head pada EfficientNet bernama `classifier`:

```python
effnetb2.classifier
```

Head aslinya mengeluarkan 1000 kelas. Kita hanya butuh 3:

```python
effnetb2.classifier = nn.Sequential(
    nn.Dropout(p=0.3, inplace=True),     # sama seperti aslinya
    nn.Linear(in_features=1408,          # sama seperti aslinya
              out_features=3))           # jumlah kelas kita
```

!!! info "Istilah: dropout"
    **Dropout** mematikan sebagian nilai secara acak saat training (di sini peluang 0,3) untuk mengurangi *overfitting*. `inplace=True` berarti tensor diubah langsung tanpa membuat salinan.

!!! warning "Periksa selalu modelmu"
    Mudah sekali lupa mengubah `out_features` sehingga tetap 1000. Periksa ringkasan model: kalau jumlah parameter yang bisa dilatih terlihat janggal, cek bentuk keluarannya.

## Memeriksa ringkasan

```python
summary(effnetb2,
        input_size=(1, 3, 224, 224),
        col_names=["input_size", "output_size", "num_params", "trainable"],
        col_width=20,
        row_settings=["var_names"])
```

Semua lapisan dasar tertulis tidak bisa dilatih, hanya `classifier` yang bisa.

| | Jumlah parameter |
|---|---|
| Total | 7.705.221 |
| Bisa dilatih | 4.227 |

Angka 4.227 berasal dari 1408 × 3 bobot ditambah 3 bias.

## Ringkasan

- Bekukan lapisan dasar, ganti `classifier`.
- Hanya 4.227 dari sekitar 7,7 juta parameter yang dilatih.
