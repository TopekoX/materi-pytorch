# Melatih ViT Buatan Sendiri

## Learning objectives

- Melatih ViT dari nol dengan `engine.train`.
- Membaca hasilnya.

## Kode training

Fungsi `engine.train` dari bab Going Modular sudah berisi loop training dan testing, jadi tidak perlu ditulis ulang.

```python
from going_modular.going_modular import engine

set_seeds()

optimizer = torch.optim.Adam(params=vit.parameters(),
                             lr=1e-3,
                             betas=(0.9, 0.999),
                             weight_decay=0.1)
loss_fn = torch.nn.CrossEntropyLoss()

results = engine.train(model=vit,
                       train_dataloader=train_dataloader,
                       test_dataloader=test_dataloader,
                       optimizer=optimizer,
                       loss_fn=loss_fn,
                       epochs=10,
                       device=device)
```

| Argumen | Arti |
|---|---|
| `model` | ViT buatan kita |
| `train_dataloader`, `test_dataloader` | Data latih dan uji |
| `optimizer`, `loss_fn` | Dari sub-bab sebelumnya |
| `epochs=10` | Model melihat seluruh data latih 10 kali |
| `device` | GPU bila tersedia |

`results` menyimpan loss dan akurasi tiap epoch untuk digambar nanti.

## Hasilnya

Angkanya berbeda tiap percobaan. Gambaran umumnya **buruk**: akurasi naik turun, dan data uji berakhir sekitar seperempat saja. Menebak acak di antara tiga kelas saja rata-rata benar sepertiga.
Ini termasuk hasil terlemah di seluruh proyek Food Vision mini.

Terasa mengecewakan setelah susah payah membangunnya. Tetapi ada kabar baik: **training berjalan**. Model buatan kita bekerja sebagai jaringan; yang perlu dicari adalah kenapa belum belajar dengan baik.

## Pikirkan

Arsitekturnya sama dengan paper. Lalu apa yang berbeda antara cara latih kita dan cara latih paper? Lihat bagian dataset, training, dan hasil di paper.

## Ringkasan

- ViT dari nol berhasil dilatih, tetapi hasilnya buruk pada data kita.
