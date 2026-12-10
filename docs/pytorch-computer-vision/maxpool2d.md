# Memahami nn.MaxPool2d

## Learning objectives

- Memahami cara kerja `nn.MaxPool2d`.
- Melihat perubahan bentuk tensor setelah konvolusi dan max pool.
- Memahami ide kompresi fitur pada CNN.

Untuk konsep yang belum dikenal, cara yang baik adalah menulis kode uji kecil dan melihat bentuk input dan outputnya.
Dokumentasi `nn.MaxPool2d` menjelaskan bahwa nilai output adalah **maksimum** dari nilai di dalam jendela (ukuran jendela ditentukan
`kernel_size`, dan lompatannya `stride`).

## Konvolusi lalu max pool

Kita lewatkan `test_image` (tensor acak berbentuk `[3, 64, 64]`) ke layer konvolusi, lalu ke layer max pool. Mencetak bentuk di setiap
langkah adalah cara favorit untuk melacak apa yang terjadi.

```python
torch.manual_seed(42)

print(f"Test image original shape: {test_image.shape}")
print(f"Test image with unsqueezed dimension: {test_image.unsqueeze(dim=0).shape}")

# Layer konvolusi dan layer max pool
conv_layer = nn.Conv2d(in_channels=3,
                       out_channels=10,
                       kernel_size=3,
                       stride=1,
                       padding=1)
max_pool_layer = nn.MaxPool2d(kernel_size=2)

# Lewat layer konvolusi
test_image_through_conv = conv_layer(test_image.unsqueeze(dim=0))
print(f"Shape after going through conv_layer(): {test_image_through_conv.shape}")

# Lalu lewat layer max pool
test_image_through_conv_and_max_pool = max_pool_layer(test_image_through_conv)
print(f"Shape after going through conv_layer() and max_pool_layer(): {test_image_through_conv_and_max_pool.shape}")
```

```text title="Output"
Test image original shape: torch.Size([3, 64, 64])
Test image with unsqueezed dimension: torch.Size([1, 3, 64, 64])
Shape after going through conv_layer(): torch.Size([1, 10, 64, 64])
Shape after going through conv_layer() and max_pool_layer(): torch.Size([1, 10, 32, 32])
```

- Layer konvolusi mengubah 3 kanal menjadi 10 (`out_channels=10`). Karena `padding=1`, tinggi dan lebar tetap 64 × 64.
  (Tanpa padding, hasilnya 62 × 62.) Isi angkanya acak, tetapi bentuknya yang penting.
- `nn.MaxPool2d` **tidak punya parameter** yang dipelajari. Ia hanya mengambil nilai maksimum dari tiap jendela 2 × 2, sehingga tinggi dan
  lebar menjadi setengahnya: 64 → 32.
- Jika `kernel_size` max pool dinaikkan menjadi 4, ruang fitur dibagi empat pada tiap sisi, sehingga makin terkompresi. Apakah itu berhasil,
  harus dicoba. Itulah sifat eksperimental machine learning.

## Contoh tensor kecil

Agar lebih terlihat, kita coba dengan tensor yang sangat kecil.

```python
torch.manual_seed(42)

# Tensor acak empat dimensi: [batch, kanal, tinggi, lebar]
random_tensor = torch.randn(size=(1, 1, 2, 2))

max_pool_layer = nn.MaxPool2d(kernel_size=2)
max_pool_tensor = max_pool_layer(random_tensor)

print(f"Random tensor:\n{random_tensor}")
print(f"Random tensor shape: {random_tensor.shape}")
print(f"Max pool tensor:\n{max_pool_tensor}")
print(f"Max pool tensor shape: {max_pool_tensor.shape}")
```

Nilai acaknya bisa berbeda, tetapi bentuknya selalu:

```text title="Output"
Random tensor shape: torch.Size([1, 1, 2, 2])
Max pool tensor shape: torch.Size([1, 1, 1, 1])
```

Tensor `2 × 2` (empat angka) diringkas menjadi satu angka, yaitu yang **terbesar** di antara keempatnya.

## Mengapa dimaksimumkan?

Jaringan saraf (atau CNN) mencoba mengambil data input dan mencari fitur yang paling mewakilinya, lalu **memampatkannya** menjadi vektor fitur.
Boleh dibilang, kecerdasan adalah kompresi: memampatkan pola yang membentuk data ke ruang berdimensi lebih kecil yang tetap mewakili data asli
dan bisa dipakai memprediksi data baru.

Urutannya pada CNN:

1. **Layer konvolusi** mempelajari fitur penting dalam gambar. Kita tidak menentukan fitur apa yang dipelajarinya.
2. **ReLU** memberi non-linearitas, bila datanya membutuhkan.
3. **Max pool** memampatkan fitur itu lebih jauh dengan mengambil nilai terbesar di tiap wilayah. Dengan mengambil maksimum, fitur yang
   paling penting di wilayah tersebut kemungkinan tetap bertahan (pada contoh gambar mobil di CNN Explainer, garis besar mobil masih terlihat,
   walau lebih berpiksel).

Bacaan tambahan: coba unggah gambarmu sendiri di CNN Explainer. Tantangan berikutnya: buat tensor dummy dan lewatkan ke seluruh model untuk melihat
perubahan bentuknya di blok konvolusi 1 dan 2.

## Ringkasan

- `nn.MaxPool2d` mengambil nilai maksimum dari jendela dan tidak punya parameter yang dipelajari.
- Dengan `kernel_size=2`, tinggi dan lebar menjadi setengahnya.
- Konvolusi mengekstrak fitur, ReLU menambah non-linearitas, dan max pool memampatkannya.
