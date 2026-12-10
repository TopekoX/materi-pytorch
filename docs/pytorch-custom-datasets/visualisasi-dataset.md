# Gambar dari Dataset Latih

## Learning objectives

- Mengambil satu gambar dan label dari `train_data` lewat indeks.
- Memeriksa bentuk dan tipe data tensor gambar dan label.
- Memplot tensor gambar dengan `permute`.

Dengan `ImageFolder`, seluruh data gambar kita sudah menjadi tensor, dan dataset kustom kita kini kompatibel dengan model PyTorch. Kita visualisasikan
satu sampelnya.

## Mengindeks dataset

```python
img, label = train_data[0][0], train_data[0][1]
print(f"Image tensor:\n{img}")
print(f"Image shape: {img.shape}")
print(f"Image datatype: {img.dtype}")
print(f"Image label: {label}")
print(f"Label datatype: {type(label)}")
```

Mengindeks `train_data[0]` menghasilkan tuple berisi tensor gambar dan labelnya. Gambar ini adalah pizza, jadi labelnya `0`. Nilai tensor gambar tidak
dicetak di sini karena panjang dan bergantung pada gambarnya, tetapi yang pasti:

```text title="Output"
Image shape: torch.Size([3, 64, 64])
Image datatype: torch.float32
Image label: 0
Label datatype: <class 'int'>
```

Kita sengaja mencetak bentuk dan tipe data. Ini bagian dari menyatu dengan data: jika nanti ada error bentuk atau error tipe data, kita sudah tahu bahwa gambar
kita `[3, 64, 64]` bertipe `float32` (tipe data bawaan PyTorch) dan labelnya `int`. Ingat tiga masalah terbesar: ketidakcocokan bentuk, device, dan tipe data.

Untuk mengubah label angka menjadi teks yang bisa dibaca manusia, indeks `class_names`:

```python
class_names[label]   # 'pizza'
```

## Memplot

Matplotlib menginginkan kanal warna di akhir, jadi kita susun ulang dimensinya dengan `permute`:

```python
# Ubah urutan dimensi: [C, H, W] -> [H, W, C]
img_permute = img.permute(1, 2, 0)

# Cetak perubahan bentuk
print(f"Original shape: {img.shape} -> [color_channels, height, width]")
print(f"Image permute shape: {img_permute.shape} -> [height, width, color_channels]")

# Plot gambar
plt.figure(figsize=(10, 7))
plt.imshow(img_permute)
plt.axis("off")
plt.title(class_names[label], fontsize=14);
```

```text title="Output"
Original shape: torch.Size([3, 64, 64]) -> [color_channels, height, width]
Image permute shape: torch.Size([64, 64, 3]) -> [height, width, color_channels]
```

`permute(1, 2, 0)` memindahkan dimensi kanal (dimensi 0) ke akhir dan menggeser dua dimensi lainnya ke depan. Mencetak perubahan bentuk membantu kita memahami
apa yang terjadi, dan mengetahui bentuk data tetap penting walau datamu bukan gambar (misalnya teks).

Gambar pizza itu tampak sangat berpiksel karena ukurannya diturunkan dari sekitar 512 × 512 menjadi 64 × 64.

Coba juga:

- Ganti indeks sampel (`train_data[0]`) dengan sampel acak.
- Ubah ukuran pada `data_transform` dan lihat hasilnya.
- Coba transformasi lain dari `torchvision.transforms`.

Dari dataset ke data loader: kita sudah punya dataset, dan sebelumnya kita memecah data menjadi batch lewat `DataLoader`. Itu langkah berikutnya.

## Ringkasan

- `train_data[i]` memberi tuple `(tensor gambar, label integer)`.
- Gambar: `torch.Size([3, 64, 64])`, bertipe `torch.float32`. Label: `int`.
- Gunakan `permute(1, 2, 0)` agar gambar bisa diplot dengan matplotlib, dan `class_names[label]` untuk nama kelas.
