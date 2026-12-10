# Model V2 (TinyVGG)

## Learning objectives

- Membangun CNN pertama dengan `nn.Conv2d` dan `nn.MaxPool2d`.
- Memahami konsep blok konvolusi dan classifier.
- Mengenali hyperparameter layer konvolusi: `kernel_size`, `stride`, `padding`.

Kita menulis `FashionMNISTModelV2`, sebuah model yang mereplikasi arsitektur **TinyVGG** dari situs CNN Explainer. Di dunia riset,
penulis makalah yang memperkenalkan sebuah model biasanya menamainya agar mudah dirujuk, misalnya TinyVGG. (Ada juga VGG, ResNet, LeNet,
AlexNet, dan lain-lain. Cari "popular CNN architectures" untuk melihat banyak pilihan.)

Model ini memakai dua layer yang belum pernah kita lihat: `nn.Conv2d` dan `nn.MaxPool2d`. Seperti layer lain, tujuannya mempelajari
fitur terbaik untuk mewakili data. Kali ini kita tulis seluruh modelnya dulu, lalu di sub-bab berikutnya kita bedah layer-layer tersebut.

## Blok konvolusi

Kombinasi beberapa layer biasanya disebut **blok konvolusi** (*convolutional block*). CNN yang lebih dalam bisa terdiri dari beberapa blok,
dan satu blok terdiri dari beberapa layer. Arsitektur secara keseluruhan terdiri dari banyak blok, seperti Lego.

Pada TinyVGG, satu blok berisi: Conv2d, ReLU, Conv2d, ReLU, MaxPool2d. Ada dua blok yang identik, lalu satu output layer.

## Kodenya

```python
class FashionMNISTModelV2(nn.Module):
    """Arsitektur model yang mereplikasi TinyVGG dari situs CNN Explainer."""
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()

        # Blok konvolusi 1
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
            nn.MaxPool2d(kernel_size=2)
        )

        # Blok konvolusi 2
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(hidden_units, hidden_units, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # Layer classifier (output)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=hidden_units * 0,  # nilai sementara, lihat sub-bab berikutnya
                      out_features=output_shape)
        )

    def forward(self, x):
        x = self.conv_block_1(x)
        print(x.shape)        # untuk melacak bentuk
        x = self.conv_block_2(x)
        print(x.shape)
        x = self.classifier(x)
        print(x.shape)
        return x
```

## Penjelasan

- **Parameter konstruktor** sama seperti biasanya: `input_shape`, `hidden_units`, `output_shape`.
- **`nn.Conv2d`**: layer konvolusi. `2d` karena data kita punya tinggi dan lebar (ada juga 1D untuk data satu dimensi dan 3D
  untuk tiga dimensi).
    - `in_channels`: jumlah kanal warna data visual. Untuk layer pertama itu `input_shape`; untuk layer berikutnya itu `hidden_units`,
      karena keluaran layer sebelumnya menjadi masukan layer ini.
    - `out_channels`: jumlah hidden unit (`hidden_units`).
    - `kernel_size`, `stride`, dan `padding`: nilai-nilai yang bisa kita atur sendiri, jadi disebut **hyperparameter**. Bisa berupa
      satu angka atau tuple (`3` sama dengan `(3, 3)`).
- **`nn.MaxPool2d(kernel_size=2)`**: layer pooling yang mengambil nilai **maksimum** dari jendela (di sini 2 × 2). Kita bahas lebih lanjut
  nanti. Layer ini tidak punya parameter yang bisa dipelajari.
- Dua blok identik: blok kedua dibuat dengan kombinasi layer yang sama, dengan `in_channels` dan `out_channels` sama dengan `hidden_units`,
  supaya aliran data lurus melewati semua layer (keluaran suatu layer cocok dengan masukan layer berikutnya).
- **Classifier**: setelah dua blok kita punya tensor multidimensi (kira-kira `[batch, 10, 13, 13]`), jadi kita ratakan dengan `nn.Flatten()`
  menjadi satu vektor fitur, lalu diteruskan ke `nn.Linear` dengan `out_features=output_shape` (satu nilai per kelas). Layer terakhir pada
  model klasifikasi biasa disebut *classifier layer*.
- Dua blok sebelumnya bertindak sebagai **feature extractor**: mempelajari pola yang paling baik mewakili data. Classifier lalu
  mengklasifikasikan fitur itu ke kelas target.
- `in_features` pada `nn.Linear` classifier kita isi sementara dengan `hidden_units * 0` supaya tidak error. Menghitung nilai sebenarnya
  kadang rumit, dan ada trik untuk menentukannya yang dibahas nanti.
- Pada `forward`, data melewati `conv_block_1`, lalu `conv_block_2`, lalu `classifier`. Kita mencetak bentuk di setiap tahap untuk
  memantau perubahannya.

Mereplikasi arsitektur yang sudah dikenal lalu mencobanya pada masalah sendiri adalah praktik yang sangat umum.

## Instance model

```python
torch.manual_seed(42)
model_2 = FashionMNISTModelV2(input_shape=1,     # jumlah kanal warna gambar kita (grayscale = 1)
                              hidden_units=10,   # sama seperti TinyVGG
                              output_shape=len(class_names)).to(device)
```

- `input_shape=1` karena gambar kita **grayscale** (satu kanal). TinyVGG pada CNN Explainer memakai gambar berwarna, jadi inputnya 3.
- `hidden_units=10`, sama seperti TinyVGG.
- `output_shape=len(class_names)`: satu nilai per kelas.

Jika ada typo pada nama argumen (misalnya `out_channels` atau `kernel_size`), akan muncul error, jadi periksa ejaannya.
Menjalankan ini dengan nilai sementara `hidden_units * 0` pada `in_features` memunculkan peringatan bahwa tensor tanpa elemen tidak
melakukan operasi (*zero-element tensors*). Kita perbaiki nanti dengan nilai yang benar.

Kamu sudah menulis banyak kode. Sebagai bacaan, jelajahi CNN Explainer selama minimal 20 menit dan pelajari bagian
*Understanding Hyperparameters*, terutama **padding**, **kernel size**, dan **stride**. Itu membuat sub-bab berikutnya lebih mudah.

## Ringkasan

- `FashionMNISTModelV2` mereplikasi TinyVGG: dua blok konvolusi (Conv2d, ReLU, Conv2d, ReLU, MaxPool2d) dan satu classifier.
- `nn.Conv2d` punya hyperparameter `kernel_size`, `stride`, dan `padding`.
- `nn.MaxPool2d` mengambil nilai maksimum dari jendela dan tidak punya parameter yang dipelajari.
- Dua blok pertama mengekstrak fitur; classifier (`Flatten` + `Linear`) mengklasifikasikannya.
