# Melatih EffNetB2

## Learning objectives

- Melatih feature extractor EfficientNet-B2 selama 10 epoch.
- Membaca kurva loss dan akurasinya.

## Loss, optimizer, dan training

```python
from going_modular.going_modular import engine

# Optimizer
optimizer = torch.optim.Adam(params=effnetb2.parameters(),
                             lr=1e-3)
# Fungsi loss
loss_fn = torch.nn.CrossEntropyLoss()

# Seed lalu latih
set_seeds()
effnetb2_results = engine.train(model=effnetb2,
                                train_dataloader=train_dataloader_effnetb2,
                                test_dataloader=test_dataloader_effnetb2,
                                epochs=10,
                                optimizer=optimizer,
                                loss_fn=loss_fn,
                                device=device)
```

- **CrossEntropyLoss** dipakai karena ini klasifikasi multikelas.
- **Adam** dengan learning rate `1e-3` adalah titik awal yang baik; boleh diubah sebagai eksperimen.
- **10 epoch** dipilih karena model terbaik di bab Experiment Tracking juga 10 epoch: tidak terlalu lama, tidak terlalu singkat.
- Hasil tiap epoch disimpan dalam dictionary `effnetb2_results`.

Pada GPU di Colab, satu epoch hanya sekitar beberapa detik, dan akurasi test mencapai kira-kira **97%**. Angkamu bisa sedikit berbeda karena unsur acak dan jenis GPU;
yang penting arahnya sama: loss turun, akurasi naik. Target akurasi 95% sudah tercapai.

## Kurva loss

Angka saja belum cukup, gambarkan:

```python
from helper_functions import plot_loss_curves

plot_loss_curves(effnetb2_results)
```

Kurvanya bagus: loss turun dan akurasi naik. Di sini **loss test lebih rendah daripada loss training**. Ini isyarat bahwa kalau dilatih lebih lama, kedua kurva mungkin bertemu
dan hasilnya bisa lebih baik lagi (tidak dijamin). Dua hal yang bisa dicoba: melatih lebih lama dan menambahkan **data augmentation** (misalnya `TrivialAugmentWide`).

Untuk sekarang hasilnya sudah cukup. Tujuan kita adalah secepatnya men-deploy lalu mengujinya.

## Ringkasan

- 10 epoch menghasilkan akurasi test sekitar 97%.
- Kurva loss menunjukkan model masih bisa ditingkatkan.
