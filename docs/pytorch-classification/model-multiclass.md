# Model Multiclass

## Learning objectives

- Menjelaskan mengapa output layer berisi satu nilai per kelas dan mengapa model mengeluarkan logit.
- Menentukan bentuk input, hidden layer, dan output untuk model multiclass.
- Membuat class model yang menerima parameter (`input_features`, `output_features`, `hidden_units`).
- Menyusun layer dengan `nn.Sequential` di dalam subclass `nn.Module`.

Kita gabungkan semua yang sudah dipelajari, kali ini untuk data multiclass. Pertanyaan untuk dipikirkan: apakah dataset
ini butuh non-linearitas, atau cukup garis lurus? Kita bangun modelnya dulu, lalu uji keduanya.

## Bentuk model

| Bagian | Nilai untuk data ini |
| --- | --- |
| Input layer (`in_features`) | 2, sesuai jumlah fitur `X` |
| Hidden layer | Bebas (hyperparameter). Dataset kecil (1000 titik, 4 kelas), jadi dibuat kecil: 8 neuron |
| Output layer (`out_features`) | **4**, satu per kelas |
| Aktivasi output | softmax (dibahas nanti) |
| Loss function | cross entropy |
| Optimizer | SGD atau Adam |

Jumlah kelas diperiksa dengan `torch.unique(y_blob_train)`, yang menghasilkan empat nilai unik.

## Mengapa bentuknya begini?

Perbedaan utama dari model biner ada di **output layer**.

- **Input = jumlah fitur.** Setiap titik punya dua koordinat (`x1`, `x2`), jadi `in_features=2`.
- **Output = jumlah kelas.** Pada klasifikasi biner, satu nilai cukup: mendekati 1 berarti kelas A, mendekati 0 berarti
  kelas B. Pada multiclass, model harus menilai **setiap kelas**. Dengan empat kelas, model mengeluarkan empat angka
  (logit), satu angka per kelas. Kelas dengan angka tertinggi menjadi prediksi.
- **Hidden unit adalah pilihan kita.** Angkanya hyperparameter, bukan ditentukan data. Dataset ini kecil (1000 titik,
  4 kelas), jadi 8 unit cukup.

Bentuk tensor yang mengalir di dalam model, untuk `N` sampel:

```text
input         [N, 2]
layer 1       [N, 8]   (Linear 2 → 8)
layer 2       [N, 8]   (Linear 8 → 8)
layer 3       [N, 4]   (Linear 8 → 4)  → empat logit per sampel
```

![Diagram BlobModel: input dua fitur, dua hidden layer masing-masing delapan unit, empat logit keluaran z0 sampai z3; softmax dan argmax dilakukan di luar model](../assets/images/model-multiclass.svg)

Perhatikan bahwa model **tidak memiliki softmax di dalamnya**. Ia berhenti pada logit. Softmax dipakai terpisah saat
kita butuh probabilitas (dibahas di sub-bab logit ke softmax), dan `nn.CrossEntropyLoss` sudah memuat softmax di dalamnya
sehingga memang meminta logit.

Dibandingkan model biner sebelumnya, hanya dua hal yang berubah: `out_features` dari 1 menjadi jumlah kelas, dan jumlah
fitur input yang mengikuti data. Struktur layer dan cara menulis `forward` tetap sama.

## Device agnostic

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
device
```

```text title="Output"
'cuda'
```

Jika tidak punya GPU, tidak masalah: datasetnya kecil dan model tidak besar.

## Class model

Kali ini class menerima parameter, supaya lebih fleksibel. Jika ada 10 kelas, cukup ubah `output_features` menjadi 10.
Jika ingin 128 hidden unit, cukup ubah `hidden_units`.

```python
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
```

```text title="Output"
BlobModel(
  (linear_layer_stack): Sequential(
    (0): Linear(in_features=2, out_features=8, bias=True)
    (1): Linear(in_features=8, out_features=8, bias=True)
    (2): Linear(in_features=8, out_features=4, bias=True)
  )
)
```

Catatan:

- Docstring ditulis dengan gaya *Google Python Style Guide*: satu kalimat deskripsi, lalu `Args`, `Returns`, dan seterusnya.
- `nn.Sequential` meneruskan data melewati layer satu per satu. Karena tidak ada logika khusus, `forward` cukup
  memanggil `self.linear_layer_stack(x)`.
- Layer kedua menerima `hidden_units` karena `in_features` harus sama dengan `out_features` layer sebelumnya. Layer
  terakhir mengeluarkan `output_features`.
- Argumen layer bernama `out_features`, bukan `output_features`. Nama parameter class kita sendiri bebas,
  tetapi `nn.Linear` memakai `out_features`.
- ReLU sengaja dikomentari sebagai tantangan: bandingkan hasil model dengan dan tanpa non-linearitas.

Bentuk model sudah cocok dengan data. Berikutnya loss function, optimizer, dan training loop.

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
```

## Ringkasan

- Output layer berisi satu logit per kelas, dan model berhenti di logit karena softmax ditangani terpisah atau oleh `CrossEntropyLoss`.
- Input = jumlah fitur (2); output = jumlah kelas (4); hidden unit adalah hyperparameter.
- Class model bisa menerima parameter agar fleksibel.
- `nn.Sequential` di dalam `nn.Module` menyederhanakan `forward`.
