# TinyVGG dari Awal

## Learning objectives

- Menulis ulang kelas TinyVGG untuk gambar berwarna.
- Menyusun dua blok konvolusi dan classifier.
- Mengenal operator fusion pada `forward`.

Kita sudah pernah membuat model ini di bab Computer Vision, tetapi berlatih membangun model PyTorch dari nol itu bagus. Perbedaan utama dengan model sebelumnya: model di bab itu
memakai gambar **hitam-putih** (satu kanal), sedangkan sekarang gambarnya **berwarna** (tiga kanal). Kita juga akan mengatur ulang bentuk `in_features` pada layer classifier.

Praktik yang umum di machine learning: temukan model yang bekerja pada masalah serupa, lalu tiru dan coba pada masalahmu.

## Kodenya

```python
class TinyVGG(nn.Module):
    """Arsitektur model yang meniru TinyVGG dari situs CNN Explainer."""
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int) -> None:
        super().__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(in_channels=input_shape,
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_units,
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,
                         stride=2)   # nilai bawaan stride sama dengan kernel_size
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            # Nilai sementara; bentuk sebenarnya dicari lewat forward pass
            nn.Linear(in_features=hidden_units * 0,
                      out_features=output_shape)
        )

    def forward(self, x: torch.Tensor):
        x = self.conv_block_1(x)
        print(x.shape)
        x = self.conv_block_2(x)
        print(x.shape)
        x = self.classifier(x)
        print(x.shape)
        return x
```

Penjelasan:

- **Blok konvolusi 1**: `Conv2d`, `ReLU`, `Conv2d`, `ReLU`, `MaxPool2d`. `in_channels` pertama adalah `input_shape` (jumlah kanal warna gambar), `out_channels` adalah `hidden_units`.
  `kernel_size=3`, `stride=1`, dan `padding=1` sama seperti di CNN Explainer. Nilai-nilai ini hyperparameter; kamu tidak harus menyalin nilai orang lain persis.
  `MaxPool2d(kernel_size=2, stride=2)`: untuk max pool, nilai bawaan `stride` sama dengan `kernel_size`.
- **Blok konvolusi 2**: kombinasi layer yang sama. Masukannya menerima keluaran blok 1, jadi `in_channels` pertamanya `hidden_units`.
- **Classifier**: `Flatten` mengubah keluaran blok konvolusi menjadi vektor fitur, lalu `Linear` dengan `out_features=output_shape` (satu keluaran per kelas; di sini tiga kelas, bukan sepuluh).
  Untuk `in_features`, kita sementara memakai `hidden_units * 0`, karena bentuk keluaran semua operasi sebelumnya belum diketahui. Kita bisa menghitungnya dengan rumus bentuk input dan output
  layer konvolusi, tetapi lebih nyaman melakukannya secara terprogram lewat forward pass dan membiarkan error memberitahu di mana yang salah.
- **`forward`**: data melewati blok 1, blok 2, lalu classifier. Kita mencetak bentuk di tiap tahap untuk membantu memeriksa.

### Operator fusion

Seluruh `forward` bisa ditulis lebih ringkas, dari dalam ke luar:

```python
def forward(self, x: torch.Tensor):
    return self.classifier(self.conv_block_2(self.conv_block_1(x)))
```

Hasilnya sama, tetapi menguntungkan dari **operator fusion**. Topik ini di luar cakupan bab ini, tetapi intinya: di balik layar ia mempercepat komputasi GPU karena semua
perhitungan terjadi dalam satu langkah. Pada versi sebelumnya, `x` ditetapkan ulang tiap kali, sehingga kita bolak-balik dari komputasi ke memori. Bacaan tambahan: tulisan
*Making Deep Learning Go Brrrr From First Principles* (Horace He) yang membahas biaya perpindahan antara memori dan komputasi, termasuk operator fusion sebagai optimasi penting
pada compiler deep learning.

## Membuat instance

```python
torch.manual_seed(42)
model_0 = TinyVGG(input_shape=3,                     # jumlah kanal warna gambar (RGB)
                  hidden_units=10,                   # sama seperti TinyVGG
                  output_shape=len(class_names)).to(device)
model_0
```

- `input_shape=3` karena gambar kita berwarna (merah, hijau, biru).
- `hidden_units=10`. Boleh juga 100, atau 64 (kelipatan 8).
- `output_shape=len(class_names)`: satu unit keluaran per kelas (tiga).
- `.to(device)` memindahkan model ke GPU.

Karena modelnya dipindahkan ke GPU dan ini butuh beberapa detik, kamu bisa merasakannya sendiri pada model besar.

Arsitektur sudah terbentuk, tetapi kita tahu `in_features` pada classifier mungkin salah. Cara mengeceknya adalah melewatkan **data dummy** ke model: salah satu cara favorit untuk memecahkan
masalah model. Itu langkah berikutnya, sekaligus memeriksa bentuk input dan output tiap layer.

## Ringkasan

- TinyVGG untuk gambar berwarna: `input_shape=3`, `output_shape=len(class_names)`.
- Dua blok konvolusi (Conv2d, ReLU, Conv2d, ReLU, MaxPool2d) dan satu classifier (Flatten, Linear).
- `in_features` classifier dicari lewat forward pass dengan data dummy.
- Menulis `forward` dari dalam ke luar memanfaatkan operator fusion.
