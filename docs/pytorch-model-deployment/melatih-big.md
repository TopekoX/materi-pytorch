# Melatih Food Vision Big

## Learning objectives

- Memakai label smoothing.
- Melatih model 101 kelas dan membaca hasilnya.

## Label smoothing

Model yang kuat bisa menjadi **terlalu percaya diri** pada satu kelas. **Label smoothing** meratakan target sedikit ke kelas lain. Gambaran dengan lima kelas:

![Probabilitas sebelum dan sesudah label smoothing](../assets/images/deploy-label-smoothing.svg)

Ini salah satu bentuk regularization, sangat mudah dipakai, dan membantu pada masalah dengan banyak kelas. Di PyTorch cukup satu parameter. Nilai 0,1 mengikuti resep tim torchvision.

## Training

```python
from going_modular.going_modular import engine

optimizer = torch.optim.Adam(params=effnetb2_food101.parameters(),
                             lr=1e-3)

loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

set_seeds()
effnetb2_food101_results = engine.train(model=effnetb2_food101,
                                        train_dataloader=train_dataloader_food101_20_percent,
                                        test_dataloader=test_dataloader_food101_20_percent,
                                        optimizer=optimizer,
                                        loss_fn=loss_fn,
                                        epochs=5,
                                        device=device)
```

!!! warning "Butuh waktu"
    Dengan GPU Tesla P100, training ini makan waktu sekitar **15 sampai 20 menit**. Di GPU lain bisa lebih lama.

## Hasil

Pada epoch pertama akurasi test sudah mendekati 50% (akurasi training masih di bawah 30%). Setelah 5 epoch, akurasi test **hampir 58%**.
Target 56,4% terlampaui, dengan **hanya 20% data**. Angkamu bisa sedikit berbeda.

Menurut perbandingan di materi, training pada paper asli memakan waktu sekitar **enam hari** dengan GPU Tesla K20X, sedangkan kita sekitar 18 menit. Paper itu terbit tahun 2014.

!!! note "Belum sepenuhnya apel dengan apel"
    Paper asli mengevaluasi pada **seluruh** data test, sedangkan kita pada 20% saja. Sebagai latihan, evaluasi model ini pada seluruh data test untuk memastikan hasilnya.

## Kurva loss

```python
from helper_functions import plot_loss_curves

plot_loss_curves(effnetb2_food101_results)
```

Loss test masih lebih rendah daripada loss training, tanda augmentasi dan label smoothing bekerja, dan model mungkin masih bisa membaik bila dilatih lebih lama.

## Ringkasan

- `CrossEntropyLoss(label_smoothing=0.1)` mengurangi rasa percaya diri berlebihan.
- 5 epoch menghasilkan akurasi test sekitar 58%.
