# Model Multiclass

## Learning objectives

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

## Device agnostic

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
device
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

## Ringkasan

- Input = jumlah fitur (2); output = jumlah kelas (4); hidden unit adalah hyperparameter.
- Class model bisa menerima parameter agar fleksibel.
- `nn.Sequential` di dalam `nn.Module` menyederhanakan `forward`.
