# Waktu Prediksi ViT

## Learning objectives

- Mengukur waktu prediksi ViT dengan cara yang sama.

## Mengulang langkah untuk ViT

```python
vit_test_pred_dicts = pred_and_store(paths=test_data_paths,
                                     model=vit,
                                     transform=vit_transforms,
                                     class_names=class_names,
                                     device="cpu")

import pandas as pd

vit_test_pred_df = pd.DataFrame(vit_test_pred_dicts)
vit_test_pred_df.head()
```

```python
vit_test_pred_df.correct.value_counts()
```

Hasil dalam materi: **148 benar dari 150**, tiga gambar lebih banyak daripada EffNetB2. Probabilitas prediksinya juga cenderung lebih yakin, tetapi waktunya lebih lama.

```python
vit_average_time_per_pred = round(vit_test_pred_df.time_for_pred.mean(), 4)
print(f"ViT average time per prediction: {vit_average_time_per_pred} seconds")

vit_stats["time_per_pred_cpu"] = vit_average_time_per_pred
vit_stats
```

Di CPU Colab, ViT kira-kira **5,5 kali lebih lambat** daripada EffNetB2: masih di bawah satu detik, tetapi jauh dari real time.

!!! tip "Latihan"
    Ukur juga waktunya di GPU, lalu bandingkan dengan CPU.

## Ringkasan

- ViT: 148/150 benar, tetapi jauh lebih lambat di CPU.
- Sekarang kedua dictionary statistik sudah lengkap.
