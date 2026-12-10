# Model V1

## Learning objectives

- Membuat model dengan layer non-linear (ReLU) di antara layer linear.
- Menjalankan model di GPU lewat kode device agnostic.
- Memahami bahwa eksperimen perlu dicoba, bukan ditebak.

Kita sampai pada tahap "perbaiki lewat eksperimen". Sering kali itu berarti membangun model yang berbeda, memakai lebih banyak
data, atau mengubah banyak hal. Kita membangun **Model V1**: model yang lebih baik dengan **non-linearitas**.

## Non-linearitas

Di bab sebelumnya kita belajar bahwa non-linearitas membantu memodelkan data non-linear (data lingkaran tidak bisa dimodelkan
dengan garis lurus). Lewat gabungan fungsi linear dan non-linear, jaringan saraf bisa memodelkan hampir semua jenis data.

Tetapi, model hanya dengan layer linear (baseline kita) sudah bekerja cukup baik pada data pakaian ini. Gambar tas, misalnya,
tampak seperti garis-garis lurus. Namun ada juga bagian yang mungkin non-linear. Sulit menebaknya, dan di situlah eksperimen berperan:
terkadang kita tidak tahu apakah sebuah model akan bekerja di datamu, jadi kita coba berbagai hal.

Model V1 mirip V0, hanya ditambah dua layer **ReLU** di antara layer linear. ReLU mengubah nilai negatif menjadi nol dan
membiarkan nilai positif.

## Kodenya

```python
class FashionMNISTModelV1(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.layer_stack = nn.Sequential(
            nn.Flatten(),  # ratakan input menjadi satu vektor
            nn.Linear(in_features=input_shape, out_features=hidden_units),
            nn.ReLU(),     # fungsi non-linear
            nn.Linear(in_features=hidden_units, out_features=output_shape),
            nn.ReLU()      # fungsi non-linear
        )

    def forward(self, x: torch.Tensor):
        return self.layer_stack(x)
```

- Kelas dengan parameter sefleksibel fungsi: bila kamu membutuhkan variasi, bangun saja ke dalam kelasnya.
- `nn.Flatten()` harus ada agar bentuknya benar (tanpanya terjadi error bentuk).
- `out_features` layer linear pertama adalah `hidden_units`, karena harus sama dengan `in_features` layer berikutnya.
- `nn.ReLU()` tidak mengubah bentuk data. Kamu bisa mengujinya dengan mencetak bentuknya.
- Biasanya layer linear diikuti fungsi non-linear, tetapi jaringan saraf bisa dikustomisasi sesuka hati; apakah hasilnya baik atau
  tidak, itu pertanyaan lain. Ini sebenarnya jaringan sebelumnya yang ditambah dua ReLU (kamu bisa mencoba dengan satu saja).

## Membuat instance di GPU

```python
torch.manual_seed(42)
model_1 = FashionMNISTModelV1(input_shape=784,                  # keluaran Flatten (28 * 28)
                              hidden_units=10,                  # sama seperti model sebelumnya
                              output_shape=len(class_names)     # satu neuron per kelas
                              ).to(device)                      # kirim ke device target

model_1
```

```text title="Output"
FashionMNISTModelV1(
  (layer_stack): Sequential(
    (0): Flatten(start_dim=1, end_dim=-1)
    (1): Linear(in_features=784, out_features=10, bias=True)
    (2): ReLU()
    (3): Linear(in_features=10, out_features=10, bias=True)
    (4): ReLU()
  )
)
```

`manual_seed` dipakai agar angkanya mendekati angkamu, karena instance baru dimulai dari angka acak. Dengan kode device
agnostic, kita cukup menulis `.to(device)`, tanpa menulis CPU secara tetap.

Periksa tempat model berada:

```python
next(model_1.parameters()).device
```

Jika GPU aktif, hasilnya perangkat `cuda` dengan indeks 0, yaitu GPU pertama yang tersedia.

Sekarang `model_1` sudah dibuat. Berikutnya: loss function dan optimizer. Petunjuknya, keduanya bisa sama persis dengan `model_0`.

## Ringkasan

- `FashionMNISTModelV1` = `FashionMNISTModelV0` + dua `nn.ReLU()`.
- Mana yang lebih baik tidak bisa ditebak dari awal, jadi lakukan eksperimen.
- `.to(device)` memindahkan model ke GPU jika tersedia.
