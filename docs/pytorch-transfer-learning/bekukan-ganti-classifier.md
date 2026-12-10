# Membekukan Layer dan Mengganti Classifier

## Learning objectives

- Membekukan layer dasar dengan `requires_grad = False`.
- Mengganti classifier head agar sesuai 3 kelas.
- Memahami layer `Dropout` dan pentingnya `in_features` yang sesuai.

Pada model feature extraction, biasanya kita membekukan layer dasar model pre-trained dan memperbarui layer keluaran agar sesuai masalah kita.

![EfficientNet sebagai feature extractor](../assets/images/efficientnet-feature-extractor.svg)

## Membekukan layer dasar

```python
# Bekukan semua layer di bagian features
for param in model.features.parameters():
    param.requires_grad = False
```

Kita tidak ingin layer-layer ini diperbarui saat melatih pada data kita, karena bobotnya sudah dipelajari dari ImageNet. `requires_grad` adalah atribut parameter yang menandakan apakah PyTorch
melacak gradiennya (dan optimizer menyesuaikannya). Dengan `False`, PyTorch tidak melacak gradien dan tidak memperbaruinya saat training.

Parameter-parameter itu adalah angka-angka (bobot dan bias) hasil belajar di ImageNet yang membentuk *backbone* EfficientNet. Kita tidak tahu persis apa yang dipelajarinya; itulah keindahan
sekaligus "kutukan" machine learning.

Jika kita jalankan lagi `summary`, kolom *trainable* kini menunjukkan bahwa layer dasar tidak trainable, sedangkan classifier masih trainable. Jumlah total parameter tetap sama, tetapi parameter
yang bisa dilatih turun menjadi hanya parameter output layer (sekitar 1,3 juta pada kepala 1000 kelas).

## Mengganti classifier

Classifier asli:

```python
model.classifier
```

```text title="Output"
Sequential(
  (0): Dropout(p=0.2, inplace=True)
  (1): Linear(in_features=1280, out_features=1000, bias=True)
)
```

Kita ganti agar keluarannya tiga kelas:

```python
# Atur seed (layer baru diinisialisasi dengan bobot acak)
torch.manual_seed(42)
torch.cuda.manual_seed(42)

# Ganti classifier head
model.classifier = torch.nn.Sequential(
    torch.nn.Dropout(p=0.2, inplace=True),
    torch.nn.Linear(in_features=1280,
                    out_features=len(class_names),   # 3 kelas
                    bias=True)
).to(device)
```

Penjelasan:

- **`Dropout(p=0.2)`**: teknik regularisasi untuk mencegah overfitting. Saat training, sebagian elemen input diset nol secara acak dengan probabilitas `p` (di sini 20%), tiap kali forward.
  Dengan menghilangkan sebagian neuron secara acak, neuron yang tersisa diharapkan mempelajari pola yang lebih bisa digeneralisasi. Nilai bawaan `p` adalah 0,5; kita memakai 0,2 seperti arsitektur asli.
  Sebagai bahan belajar tambahan, cari tahu lebih jauh tentang dropout. Hal yang sama berlaku untuk layer lain (misalnya SiLU, yang mirip ReLU): cari saja di dokumentasi.
- **`in_features=1280`** harus sama dengan ukuran vektor fitur dari layer sebelumnya. Jika kita menuliskan 1000, akan terjadi *shape mismatch*. Perhatikan bahwa jika ukuran input gambar
  atau arsitektur berbeda, angka ini bisa berbeda.
- **`out_features=len(class_names)`**: jumlah kelas kita (3), bukan 1000 dari ImageNet.
- Seed diatur karena layer baru dibuat dengan bobot acak, dan `.to(device)` memindahkannya ke device target agar seluruh komponen model berada di device yang sama. (Model utama juga dipindahkan
  dengan `.to(device)` saat dibuat.)

Setelah dijalankan, `model.classifier` menjadi:

```text title="Output"
Sequential(
  (0): Dropout(p=0.2, inplace=True)
  (1): Linear(in_features=1280, out_features=3, bias=True)
)
```

## Hasil pada ringkasan

Jalankan `summary` lagi dan bandingkan. Sekarang kita punya EfficientNet yang *sebagian trainable*: layer dasar dibekukan, dan classifier head disesuaikan dengan masalah kita. Perbedaan parameter
sangat besar: jumlah parameter total sekitar 4 juta (4.011.391), tetapi **hanya 3.843 parameter yang trainable**, yaitu layer keluaran
(1280 × 3 bobot + 3 bias). Semua parameter lain berasal langsung dari ImageNet dan dibekukan.

Pertanyaan: apakah model ini akan lebih baik atau lebih buruk daripada TinyVGG pada data pizza, steak, dan sushi? Kita latih di sub-bab berikutnya.

## Ringkasan

- `for param in model.features.parameters(): param.requires_grad = False` membekukan layer dasar.
- Classifier diganti `Sequential(Dropout(p=0.2), Linear(1280, 3))`; `in_features` harus tetap 1280.
- Parameter yang dilatih turun dari jutaan menjadi 3.843 sehingga training cepat.
