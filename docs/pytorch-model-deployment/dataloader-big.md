# DataLoader Food101

## Learning objectives

- Membuat DataLoader langsung dari objek dataset.

## Mengapa tidak pakai `create_dataloaders`?

Fungsi `create_dataloaders` membaca gambar dari **folder**. Sekarang data kita sudah berbentuk objek dataset, jadi kita pakai `torch.utils.data.DataLoader` langsung.

```python
import os
import torch

BATCH_SIZE = 32
NUM_WORKERS = 2

train_dataloader_food101_20_percent = torch.utils.data.DataLoader(train_data_food101_20_percent,
                                                                  batch_size=BATCH_SIZE,
                                                                  shuffle=True,
                                                                  num_workers=NUM_WORKERS)

test_dataloader_food101_20_percent = torch.utils.data.DataLoader(test_data_food101_20_percent,
                                                                 batch_size=BATCH_SIZE,
                                                                 shuffle=False,
                                                                 num_workers=NUM_WORKERS)

len(train_dataloader_food101_20_percent), len(test_dataloader_food101_20_percent)
```

```text title="Output"
(474, 158)
```

| Argumen | Arti |
|---|---|
| `batch_size` | Gambar per batch. Kurangi bila kehabisan memori |
| `shuffle` | Acak urutan; hanya untuk data training |
| `num_workers` | Jumlah proses pemuat data. `0` berarti tanpa multiproses |

Nilai `num_workers` terbaik **bergantung perangkat keras** dan perlu dicoba-coba. Umumnya 1 sampai 4, dan manfaatnya mengecil bila terlalu besar.

## Ringkasan

- 474 batch training dan 158 batch test.
