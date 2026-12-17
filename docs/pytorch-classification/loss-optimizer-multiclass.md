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

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan. `torch.manual_seed(42)` ditambahkan
sebelum model dibuat agar hasilnya bisa diulang.

```python
import torch
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split

# Hyperparameter pembuatan data
NUM_CLASSES = 4
NUM_FEATURES = 2
RANDOM_SEED = 42

# 1. Buat data multiclass
X_blob, y_blob = make_blobs(n_samples=1000,
                            n_features=NUM_FEATURES,
                            centers=NUM_CLASSES,
                            cluster_std=1.5,  # sebaran gugus
                            random_state=RANDOM_SEED)

# 2. Ubah menjadi tensor
X_blob = torch.from_numpy(X_blob).type(torch.float)
y_blob = torch.from_numpy(y_blob).type(torch.LongTensor)

# 3. Bagi menjadi data latih dan uji
X_blob_train, X_blob_test, y_blob_train, y_blob_test = train_test_split(X_blob,
                                                                        y_blob,
                                                                        test_size=0.2,
                                                                        random_state=RANDOM_SEED)

# 4. Visualisasi
plt.figure(figsize=(10, 7))
plt.scatter(X_blob[:, 0], X_blob[:, 1], c=y_blob, cmap=plt.cm.RdYlBu);
plt.show()

device = "cuda" if torch.cuda.is_available() else "cpu"
device

torch.manual_seed(42)
torch.cuda.manual_seed(42)

from torch import nn

class BlobModel(nn.Module):
    def __init__(self, input_features, output_features, hidden_units=8):
        """Menginisialisasi model klasifikasi multiclass.

        Args:
            input_features (int): Jumlah fitur input model.
            output_features (int): Jumlah fitur output (jumlah kelas).
            hidden_units (int): Jumlah hidden unit antar layer, bawaan 8.
        """
        super().__init__()
        self.linear_layer_stack = nn.Sequential(
            nn.Linear(in_features=input_features, out_features=hidden_units),
            # nn.ReLU(),  # bisa disisipkan di antara layer (apakah data ini perlu?)
            nn.Linear(in_features=hidden_units, out_features=hidden_units),
            # nn.ReLU(),
            nn.Linear(in_features=hidden_units, out_features=output_features)
        )

    def forward(self, x):
        return self.linear_layer_stack(x)

model_4 = BlobModel(input_features=2,
                    output_features=4,
                    hidden_units=8).to(device)
model_4

# Loss function untuk klasifikasi multiclass
loss_fn = nn.CrossEntropyLoss()

# Optimizer untuk klasifikasi multiclass
optimizer = torch.optim.SGD(params=model_4.parameters(),
                            lr=0.1)
```

## Ringkasan

- Regresi: `L1Loss`/`MSELoss`. Biner: `BCEWithLogitsLoss`. Multiclass: `CrossEntropyLoss`.
- `weight` pada `CrossEntropyLoss` berguna untuk dataset tidak seimbang.
- Optimizer SGD dengan `lr=0.1` tetap bisa dipakai.
