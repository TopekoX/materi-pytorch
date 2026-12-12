# Menyimpan dan Cek Ukuran

## Learning objectives

- Menyimpan model dan memeriksa ukuran berkasnya.

## Menyimpan

Model yang hasilnya bagus sebaiknya disimpan agar tidak perlu dilatih ulang. Fungsi `utils.save_model` dibuat di bab Going Modular.

```python
from going_modular.going_modular import utils

utils.save_model(model=pretrained_vit,
                 target_dir="models",
                 model_name="08_pretrained_vit_feature_extractor_pizza_steak_sushi.pth")
```

- `target_dir` adalah folder tujuan.
- `.pth` adalah akhiran yang lazim untuk berkas bobot PyTorch.

## Kenapa ukuran penting?

Di machine learning, model besar sering lebih akurat. Tetapi aplikasi di ponsel atau browser tidak punya GPU 16 GB seperti Colab; ada **batas ukuran** dan komputasi.

```python
from pathlib import Path

pretrained_vit_model_size = Path("models/08_pretrained_vit_feature_extractor_pizza_steak_sushi.pth").stat().st_size // (1024*1024)
print(f"Pretrained ViT feature extractor model size: {pretrained_vit_model_size} MB")
```

- `Path(...)` menunjuk ke berkas.
- `.stat().st_size` memberi ukurannya dalam **byte**.
- `// (1024*1024)` mengubah byte menjadi kira-kira megabyte.

Hasilnya sekitar **327 MB**. Yang tersimpan adalah semua bobot, termasuk yang dibekukan.

## Pikirkan

Apakah 327 MB terlalu besar? Bandingkan dengan EfficientNet_B2 dari bab Experiment Tracking yang hanya sekitar 29 MB.

## Ringkasan

- Simpan model dengan `utils.save_model`.
- ViT-B/16 berukuran sekitar 327 MB.
