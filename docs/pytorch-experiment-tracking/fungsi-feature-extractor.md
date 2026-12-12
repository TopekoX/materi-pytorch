# Fungsi Feature Extractor

## Learning objectives

- Membuat feature extractor EfficientNet_B2 dan membandingkannya dengan B0.
- Membungkus pembuatan model dalam dua fungsi agar tiap eksperimen memakai model baru.
- Memahami pentingnya mencocokkan `in_features` classifier.

Kita butuh dua fungsi: (1) feature extractor `torchvision.models.efficientnet_b0` dengan layer dasar beku dan classifier kustom, dan (2) hal yang sama untuk `efficientnet_b2`. Singkatnya, model nomor satu
adalah **effnetb0** dan nomor dua **effnetb2**.

## Membandingkan B0 dan B2

Weights dan modelnya dibuat dengan cara yang sama:

```python
weights = torchvision.models.EfficientNet_B2_Weights.DEFAULT
effnetb2 = torchvision.models.efficientnet_b2(weights=weights)
```

(Pastikan `torchvision` 0.13 atau lebih baru.) Strukturnya mirip B0: `features`, `avgpool`, dan `classifier`. Jika ada beberapa model dengan nama sama dan angka yang naik (B0, B2, ...), umumnya
itu **arsitektur yang sama yang diskalakan**: lebih banyak layer, parameter, atau hidden unit.

Perbedaan penting pada classifier:

| | EfficientNet_B0 | EfficientNet_B2 |
| --- | --- | --- |
| `in_features` | 1280 | 1408 |
| Dropout `p` | 0,2 | 0,3 |

Jika `in_features` tidak diubah ke 1408 untuk B2, kita mendapat **error bentuk** saat perkalian matriks (`1408` dengan `1280` tidak bisa dikalikan). Saat menjelajahi model baru,
pastikan bentuk masukan dan keluaran tiap layer cocok, termasuk layer terakhir.

## Dua fungsi

```python
OUT_FEATURES = len(class_names)   # 3

def create_effnetb0():
    # 1. Weights terbaik dan model
    weights = torchvision.models.EfficientNet_B0_Weights.DEFAULT
    model = torchvision.models.efficientnet_b0(weights=weights).to(device)

    # 2. Bekukan layer dasar
    for param in model.features.parameters():
        param.requires_grad = False

    # 3. Ganti classifier head
    set_seeds()
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features=1280, out_features=OUT_FEATURES)
    ).to(device)

    # 4. Beri nama agar mudah dilacak
    model.name = "effnetb0"
    print(f"[INFO] Created new {model.name} model.")
    return model

def create_effnetb2():
    weights = torchvision.models.EfficientNet_B2_Weights.DEFAULT
    model = torchvision.models.efficientnet_b2(weights=weights).to(device)

    for param in model.features.parameters():
        param.requires_grad = False

    set_seeds()
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features=1408, out_features=OUT_FEATURES)
    ).to(device)

    model.name = "effnetb2"
    print(f"[INFO] Created new {model.name} model.")
    return model
```

Atribut `model.name` hanya kebiasaan kita untuk melacak model yang dipakai di tiap eksperimen. Bisa juga fungsi dijadikan satu dengan logika pemilihan model; di sini sengaja dibuat dua fungsi saja.

## Memeriksa dengan torchinfo

Coba kedua fungsi dengan `summary` (input `(32, 3, 224, 224)`):

```python
created_model_test_effnetb0 = create_effnetb0()
summary(created_model_test_effnetb0, input_size=(32, 3, 224, 224), verbose=0,
        col_names=["input_size", "output_size", "num_params", "trainable"],
        col_width=20, row_settings=["var_names"])
```

Hasilnya:

- **effnetb0**: layer dasar beku, classifier trainable, total sekitar 4 juta parameter dengan 3.843 yang trainable.
- **effnetb2**: total sekitar 7,7 juta parameter dengan 4.227 yang trainable (1408 × 3 bobot ditambah 3 bias).

Jadi B2 sekitar dua kali lebih besar dari B0 dalam total parameter, sementara parameter trainable keduanya sama-sama sedikit.

## Siap menjalankan eksperimen

Semua bagian sudah ada: dua dataset (10% dan 20%), dua arsitektur feature extractor (B0 dan B2), dan jumlah epoch yang tinggal diatur sebagai parameter `train`. Selanjutnya kita menyusun kode untuk
menjalankan semua eksperimen sekaligus dan melacak hasilnya, dan kamu boleh mencobanya sendiri dulu.

## Ringkasan

- Dua fungsi, `create_effnetb0` dan `create_effnetb2`, membuat feature extractor baru tiap dipanggil.
- B2 memakai `in_features=1408` dan dropout 0,3; B0 memakai 1280 dan 0,2.
- Bentuk layer harus cocok; periksa dengan `torchinfo.summary`.
