# Loss dan Optimizer Multiclass

## Learning objectives

- Memilih loss function untuk klasifikasi multiclass.
- Mengenal parameter `weight` pada `CrossEntropyLoss`.
- Membuat loss function dan optimizer untuk model multiclass.

## Mencari loss function

Loss function PyTorch ada di `torch.nn`. Beberapa hal yang sudah kita kenal:

- `L1Loss` dan `MSELoss` untuk regresi (memprediksi angka).
- `BCELoss` / `BCEWithLogitsLoss` untuk klasifikasi biner.
- **`CrossEntropyLoss`** untuk klasifikasi multiclass.

Di PyTorch, loss function juga disebut *criterion*. Di tempat lain ia disebut *cost function*.

Menurut dokumentasi, `CrossEntropyLoss` menghitung cross entropy antara input dan target, dan berguna untuk melatih
masalah klasifikasi dengan *C* kelas.

### Parameter `weight`

Jika diberikan, `weight` adalah tensor 1D yang memberi bobot untuk tiap kelas. Ini berguna saat dataset **tidak
seimbang**. Contoh: hanya ada 10 sampel titik kuning, sedangkan titik biru 500. Dataset kita seimbang (jumlah sampel tiap kelas
sama), jadi kita tidak memakainya.

Untuk belajar lebih lanjut, cari "cross entropy loss" di ML Glossary, Wikipedia, atau Machine Learning Mastery.

## Kode

```python
# Loss function untuk klasifikasi multiclass
loss_fn = nn.CrossEntropyLoss()

# Optimizer untuk klasifikasi multiclass
optimizer = torch.optim.SGD(params=model_4.parameters(),
                            lr=0.1)
```

Optimizer sangat fleksibel dan bekerja baik di banyak masalah. Dua yang paling umum adalah SGD dan Adam, tetapi
`torch.optim` memiliki lebih banyak pilihan. Learning rate adalah hyperparameter, jadi silakan coba nilai lain.

## Selanjutnya

Sebelum membuat training loop, lihat dulu apa keluaran model dan cara mengubahnya menjadi label, di sub-bab berikutnya.
Tantangan: coba lewatkan `X_blob_test` ke `model_4` dan perhatikan apa yang terjadi.

## Ringkasan

- Regresi: `L1Loss`/`MSELoss`. Biner: `BCEWithLogitsLoss`. Multiclass: `CrossEntropyLoss`.
- `weight` pada `CrossEntropyLoss` berguna untuk dataset tidak seimbang.
- Optimizer SGD dengan `lr=0.1` tetap bisa dipakai.
