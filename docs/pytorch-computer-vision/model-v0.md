# Model V0

## Learning objectives

- Membangun model baseline `FashionMNISTModelV0` dengan `nn.Flatten` dan dua layer linear.
- Menyelaraskan `input_shape`, `hidden_units`, dan `output_shape`.
- Menguji bentuk model dengan *dummy forward pass*.

## Kelas modelnya

```python
from torch import nn

class FashionMNISTModelV0(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.layer_stack = nn.Sequential(
            nn.Flatten(),  # ratakan gambar menjadi satu vektor
            nn.Linear(in_features=input_shape, out_features=hidden_units),
            nn.Linear(in_features=hidden_units, out_features=output_shape)
        )

    def forward(self, x):
        return self.layer_stack(x)
```

Penjelasan:

- Konstruktor menerima `input_shape`, `hidden_units`, dan `output_shape` (dengan *type hint* bilangan bulat). Bentuk input
  dan output sangat penting bagi model machine learning.
- `nn.Sequential` meneruskan data layer demi layer. Layer pertama `nn.Flatten()` meratakan dimensi gambar. Lalu dua layer
  `nn.Linear`.
- `out_features` layer pertama (`hidden_units`) harus sama dengan `in_features` layer berikutnya, karena input suatu layer harus
  cocok dengan output layer sebelumnya.
- Setiap subclass `nn.Module` harus menimpa `forward`. Di sini `forward` hanya mengembalikan `self.layer_stack(x)`: input
  (satu batch) dilewatkan ke flatten, lalu linear pertama, lalu linear kedua.
- Flatten tidak punya parameter yang bisa dipelajari. Hanya dua layer linear. Dan **tidak ada non-linearitas**. Apakah ini akan
  cukup? Kita lihat setelah model dilatih.

## Membuat instance

```python
torch.manual_seed(42)

# Buat model dengan parameter input
model_0 = FashionMNISTModelV0(
    input_shape=784,                 # 28 * 28
    hidden_units=10,                 # jumlah hidden unit
    output_shape=len(class_names)    # satu per kelas
).to("cpu")

model_0
```

```text title="Output"
FashionMNISTModelV0(
  (layer_stack): Sequential(
    (0): Flatten(start_dim=1, end_dim=-1)
    (1): Linear(in_features=784, out_features=10, bias=True)
    (2): Linear(in_features=10, out_features=10, bias=True)
  )
)
```

- `input_shape=784` karena output `Flatten` (28 × 28) menjadi input layer linear. Dokumentasi `nn.Linear` menyebutkan
  `in_features` adalah ukuran tiap sampel input.
- `output_shape=len(class_names)`: satu output per kelas (10).
- Model sengaja ditaruh di **CPU** dulu. Nanti kita bandingkan kecepatannya di CPU dan GPU.

## Dummy forward pass

Cara baik memeriksa apakah bentuk model benar adalah *dummy forward pass*:

```python
dummy_x = torch.rand([1, 1, 28, 28])  # satu batch, satu kanal, 28 x 28
model_0(dummy_x).shape
```

```text title="Output"
torch.Size([1, 10])
```

Keluarannya sepuluh logit, **satu per kelas**, persis seperti yang kita mau.

### Apa jadinya tanpa Flatten?

Jika `nn.Flatten()` dihapus, error: dua bentuk tidak bisa dikalikan (`mat1 and mat2 shapes cannot be multiplied`).
Jika `input_shape` diubah menjadi 28, tidak ada error perkalian tetapi hasilnya `[1, 28, 10]`, yaitu 28 sampel berisi
sepuluh nilai, bukan yang kita mau. Kita ingin memadatkan gambar menjadi **satu vektor**, itulah gunanya flatten.

Kesalahan ketidakcocokan bentuk tensor adalah salah satu kesalahan terbesar di machine learning. Awalnya agak rumit, tetapi
menyenangkan setelah berhasil. Ingat data yang kamu pakai, dan periksa dokumentasi tentang bentuk input yang diharapkan
suatu layer.

## Isi model

```python
model_0.state_dict()
```

Hasilnya: layer pertama punya `weight` dan `bias`, dan layer kedua juga punya `weight` dan `bias`. Nilainya awalnya acak.
Inti deep learning adalah melewatkan data ke model dan memakai optimizer untuk memperbarui nilai-nilai acak itu agar lebih
baik mewakili **fitur** data. Fitur bisa berupa apa saja, misalnya pada gambar tas: pegangan melengkung di atas, ada sisi di
kiri dan kanan. Kita **tidak** memberi tahu model fitur apa yang harus dipelajari. Keajaiban machine learning adalah model
menemukannya sendiri, dan bobot serta bias itulah yang mewakili fitur-fitur di gambar kita.

## Ringkasan

- `FashionMNISTModelV0` = `nn.Flatten` + dua `nn.Linear`, tanpa non-linearitas.
- `input_shape=784`, `hidden_units=10`, `output_shape=10` (jumlah kelas).
- Dummy forward pass memeriksa bentuk model: hasilnya `[1, 10]`.
- Ketidakcocokan bentuk adalah error yang sangat umum, jadi periksa bentuk input yang diharapkan tiap layer.
