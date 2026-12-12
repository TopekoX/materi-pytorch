# Loss dan Optimizer

## Learning objectives

- Memilih optimizer dan loss function berdasarkan paper.

## Dua hal yang dibutuhkan untuk training

- **Loss function** mengukur seberapa salah prediksi model.
- **Optimizer** memperbarui bobot agar loss mengecil.

## Mencari optimizer di paper

Saat mencari di paper, muncul nama SGD dan Adam. Bagian *Training & Fine-tuning* menyebut semua model dilatih dengan **Adam**, dengan:

| Pengaturan | Nilai | Arti sederhana |
|---|---|---|
| \(\beta_1\) | 0.9 | Seberapa besar rata-rata gradien sebelumnya diingat |
| \(\beta_2\) | 0.999 | Hal yang sama untuk kuadrat gradien |
| Weight decay | 0.1 | Kekuatan regularisasi bobot |
| Batch size | 4096 | Terlalu besar untuk kita |

Nilai beta paper sama dengan bawaan PyTorch. Fungsi yang sudah masuk pustaka standar biasanya punya nilai bawaan yang baik.

**Weight decay** adalah teknik **regularisasi** (pencegah overfitting): penalti kecil atas besarnya bobot ditambahkan, sehingga bobot tidak tumbuh terlalu besar.

**Learning rate** (`lr`) menentukan besar langkah tiap pembaruan. Table 3 memuat pengaturannya, termasuk *warmup* dan *decay*. Kita mulai sesederhana mungkin dengan \(10^{-3}\) (0.001).

```python
optimizer = torch.optim.Adam(params=vit.parameters(),
                             lr=1e-3,
                             betas=(0.9, 0.999),   # sama dengan bawaan
                             weight_decay=0.1)     # bawaan PyTorch: 0
```

`params=vit.parameters()` memberi tahu optimizer bobot mana saja yang boleh diubah. `weight_decay` perlu ditulis karena bawaannya 0.

## Loss function

Paper tidak menyebut loss function yang dipakai; tampaknya dianggap sudah jelas. Karena ini **klasifikasi multiclass** (lebih dari dua kelas), kita pakai cross entropy:

```python
loss_fn = torch.nn.CrossEntropyLoss()
```

`CrossEntropyLoss` menerima logit mentah, jadi model tidak perlu layer softmax di akhir.

## Ringkasan

- Adam dengan `lr=1e-3` dan `weight_decay=0.1`.
- `CrossEntropyLoss` untuk klasifikasi 3 kelas.
