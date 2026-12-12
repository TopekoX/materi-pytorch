# Menyimpan Model

## Learning objectives

- Menyimpan `state_dict` model ke file.
- Mengukur ukuran file dalam megabyte.

## Menyimpan

```python
from going_modular.going_modular import utils

utils.save_model(model=effnetb2,
                 target_dir="models",
                 model_name="09_pretrained_effnetb2_feature_extractor_pizza_steak_sushi_20_percent.pth")
```

Nama filenya panjang, tetapi jelas: kita tahu isinya tanpa harus menebak. `save_model` menyimpan **state_dict**, yaitu kumpulan bobot model.

## Mengapa ukuran model penting?

Model bisa saja sangat akurat, tetapi kalau filenya terlalu besar, perangkat tujuan mungkin **tidak bisa menyimpan atau menjalankannya**.
"Terlalu besar" itu relatif, bergantung pada perangkatnya.

## Mengukur ukuran

```python
from pathlib import Path

pretrained_effnetb2_model_size = round(Path("models/09_pretrained_effnetb2_feature_extractor_pizza_steak_sushi_20_percent.pth").stat().st_size / (1024*1024), 2)
print(f"Pretrained EffNetB2 feature extractor model size: {pretrained_effnetb2_model_size} MB")
```

- `Path(...).stat()` mengambil informasi tentang file.
- `.st_size` adalah ukurannya dalam **byte**.
- Dibagi `1024 * 1024` menjadi **megabyte**.
- `round(..., 2)` membulatkan ke dua angka di belakang koma.

Hasilnya sekitar **29,8 MB**, di bawah 30 MB. Catat angka ini untuk dibandingkan nanti.

## Ringkasan

- Simpan model dengan `utils.save_model`.
- EffNetB2 feature extractor berukuran sekitar 30 MB.
