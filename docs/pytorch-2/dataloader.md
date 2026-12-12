# DataLoader

## Learning objectives

- Membuat DataLoader dengan banyak *worker*.

## Kenapa worker penting?

GPU jarang menjadi penghambat. Yang sering menghambat adalah **memuat data** dan memindahkannya dari CPU ke GPU.
Parameter `num_workers` menentukan berapa proses CPU yang membantu memuat data.

```python
import os
from torch.utils.data import DataLoader

NUM_WORKERS = os.cpu_count() # pakai semua core CPU

train_dataloader = DataLoader(dataset=train_dataset,
                              batch_size=BATCH_SIZE,
                              shuffle=True,
                              num_workers=NUM_WORKERS)

test_dataloader = DataLoader(dataset=test_dataset,
                             batch_size=BATCH_SIZE,
                             shuffle=False,
                             num_workers=NUM_WORKERS)

print(f"Train dataloader length: {len(train_dataloader)} batches of size {BATCH_SIZE}")
print(f"Test dataloader length: {len(test_dataloader)} batches of size {BATCH_SIZE}")
print(f"Using number of workers: {NUM_WORKERS}")
```

Dengan `BATCH_SIZE = 128`:

```text title="Output (dua baris pertama)"
Train dataloader length: 391 batches of size 128
Test dataloader length: 79 batches of size 128
```

Jumlah worker bergantung pada mesin. Colab gratis biasanya hanya 2 CPU, sedangkan Colab Pro bisa lebih banyak.

- `shuffle=True` pada data train supaya model tidak menghafal urutan.
- `shuffle=False` pada data test karena evaluasi tidak butuh urutan acak.

!!! tip "Lebih banyak tidak selalu lebih baik"
    Umumnya makin banyak worker makin cepat, tetapi sebagian orang mendapati manfaatnya mentok di sekitar **4 x jumlah GPU**
    (4 worker untuk 1 GPU). Coba beberapa nilai di mesinmu.

## Latihan

Ganti `NUM_WORKERS` dengan 1, 4, dan semua core, lalu bandingkan waktu per epoch.

## Ringkasan

- `num_workers=os.cpu_count()` mempercepat pemuatan data.
- 391 batch train dan 79 batch test pada batch size 128.
