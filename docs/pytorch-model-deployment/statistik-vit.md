# Statistik ViT

## Learning objectives

- Menyimpan model ViT dan mengukur ukurannya.
- Mengumpulkan statistik ViT.

## Menyimpan model

```python
from going_modular.going_modular import utils

utils.save_model(model=vit,
                 target_dir="models",
                 model_name="09_pretrained_vit_feature_extractor_pizza_steak_sushi_20_percent.pth")
```

## Ukuran model

```python
pretrained_vit_model_size = round(Path("models/09_pretrained_vit_feature_extractor_pizza_steak_sushi_20_percent.pth").stat().st_size / (1024*1024), 2)
print(f"Pretrained ViT feature extractor model size: {pretrained_vit_model_size} MB")
```

Hasilnya sekitar **327 MB**, padahal EffNetB2 hanya sekitar 30 MB.

Kalau daya komputasi tak terbatas, kita tentu memilih model terbesar dan terbaik. Tetapi di ponsel atau Raspberry Pi, file sebesar ini bisa jadi tidak muat.

## Parameter dan dictionary

```python
vit_total_params = sum(torch.numel(param) for param in vit.parameters())
vit_total_params
```

```text title="Output"
85800963
```

```python
vit_stats = {"test_loss": vit_results["test_loss"][-1],
             "test_acc": vit_results["test_acc"][-1],
             "number_of_parameters": vit_total_params,
             "model_size (MB)": pretrained_vit_model_size}
vit_stats
```

Kuncinya sama persis dengan `effnetb2_stats`, supaya keduanya bisa digabung dalam satu tabel.

## Ringkasan

- ViT: sekitar 86 juta parameter dan 327 MB.
- Lebih akurat sedikit, jauh lebih besar.
