# DataLoader EffNetB2

## Learning objectives

- Membuat DataLoader dengan transform milik EfficientNet-B2.

## Memakai `data_setup`

Fungsinya sudah kita tulis di bab Going Modular:

```python
from going_modular.going_modular import data_setup

train_dataloader_effnetb2, test_dataloader_effnetb2, class_names = data_setup.create_dataloaders(train_dir=train_dir,
                                                                                                 test_dir=test_dir,
                                                                                                 transform=effnetb2_transforms,
                                                                                                 batch_size=32)
```

| Argumen | Arti |
|---|---|
| `train_dir`, `test_dir` | Folder data training dan test |
| `transform` | Pengolahan gambar; di sini transform EffNetB2 |
| `batch_size` | Jumlah gambar per batch |

```python
len(train_dataloader_effnetb2), len(test_dataloader_effnetb2), class_names
```

```text title="Output"
(15, 5, ['pizza', 'steak', 'sushi'])
```

Artinya ada 15 batch data training dan 5 batch data test. `class_names` akan sering dipakai untuk mengubah angka prediksi menjadi nama makanan.

## Ringkasan

- Pakai transform yang sesuai dengan model.
- Hasilnya: dua DataLoader dan daftar `class_names`.
