# Folder Food Vision Big

## Learning objectives

- Menyimpan model FoodVision Big.
- Menyiapkan folder demonya.

## Menyimpan dan memuat ulang

```python
from going_modular.going_modular import utils

effnetb2_food101_model_path = "09_pretrained_effnetb2_feature_extractor_food101_20_percent.pth"

utils.save_model(model=effnetb2_food101,
                 target_dir="models",
                 model_name=effnetb2_food101_model_path)
```

Pastikan bisa dimuat lagi:

```python
loaded_effnetb2_food101, effnetb2_transforms = create_effnetb2_model(num_classes=101)

loaded_effnetb2_food101.load_state_dict(torch.load("models/09_pretrained_effnetb2_feature_extractor_food101_20_percent.pth"))
```

Model harus dibuat dengan `num_classes=101` agar bentuk bobotnya cocok.

## Ukuran model

```python
pretrained_effnetb2_food101_model_size = round(Path("models", effnetb2_food101_model_path).stat().st_size / (1024*1024), 2)
print(f"Pretrained EffNetB2 feature extractor Food101 model size: {pretrained_effnetb2_food101_model_size} MB")
```

Ukurannya sekitar **30 MB**, hampir sama dengan FoodVision Mini, karena yang bertambah hanya parameter di lapisan terakhir.
Artinya kecepatan prediksinya juga seharusnya tetap mirip.

## Struktur folder

```text
demos/
└── foodvision_big/
    ├── 09_pretrained_effnetb2_feature_extractor_food101_20_percent.pth
    ├── app.py
    ├── class_names.txt
    ├── examples/
    │   └── 04-pizza-dad.jpg
    ├── model.py
    └── requirements.txt
```

Bedanya dengan versi Mini hanya ada `class_names.txt`.

```python
foodvision_big_demo_path = Path("demos/foodvision_big/")
foodvision_big_demo_path.mkdir(parents=True, exist_ok=True)
(foodvision_big_demo_path / "examples").mkdir(parents=True, exist_ok=True)
```

## Contoh gambar dan file model

```python
!wget https://raw.githubusercontent.com/mrdbourke/pytorch-deep-learning/main/images/04-pizza-dad.jpeg
!mv 04-pizza-dad.jpeg demos/foodvision_big/examples/04-pizza-dad.jpg

!mv models/09_pretrained_effnetb2_feature_extractor_food101_20_percent.pth demos/foodvision_big
```

`wget` mengunduh gambar, `mv` memindahkan (sekaligus mengganti nama). Gambar contoh boleh apa saja, sebaiknya makanan yang termasuk 101 kelas.
Perintah `mv` model akan error bila dijalankan dua kali karena filenya sudah pindah.

## Ringkasan

- Model 101 kelas tetap sekitar 30 MB.
- Folder demo sama seperti versi Mini, ditambah `class_names.txt`.
