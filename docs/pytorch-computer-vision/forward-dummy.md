# Forward Pass dengan Data Dummy

## Learning objectives

- Melewatkan tensor dummy ke seluruh model CNN.
- Melacak bentuk tensor di setiap blok.
- Menghitung `in_features` layer classifier dengan trik mencetak bentuk.

Kita sudah mereplikasi arsitektur TinyVGG: layer input, layer konvolusi, aktivasi, pooling, dan layer output. Sekarang kita lihat apa yang
terjadi ketika data melewati seluruh model. Praktik yang umum: replikasi model yang kamu temukan, lalu uji dengan data sendiri. Kita mulai
dari data dummy untuk memastikan modelnya jalan.

## Tensor dummy

Gambar FashionMNIST berbentuk `[1, 28, 28]`. Kita buat tensor acak dengan bentuk yang sama:

```python
rand_image_tensor = torch.randn(size=(1, 28, 28))
rand_image_tensor.shape
```

```text title="Output"
torch.Size([1, 28, 28])
```

Kita hanya ingin menguji bentuk input dan output: apakah tensor acak ini bisa melewati seluruh model?

## Tiga error umum

Mencoba `model_2(rand_image_tensor)` langsung akan menimbulkan error, dan ini sekaligus contoh tiga masalah terbesar deep learning:

1. **Shape mismatch**: model mengharapkan empat dimensi, tensor kita tiga. Solusi: `unsqueeze(dim=0)` untuk menambah dimensi batch.
   (Versi PyTorch yang lebih baru mungkin tidak memunculkan error ini.)
2. **Device mismatch**: model ada di GPU, tensor di CPU. Solusi: `.to(device)`.
3. **Data type mismatch** (dtype) adalah yang ketiga, yang tidak muncul di sini.

```python
model_2(rand_image_tensor.unsqueeze(dim=0).to(device))
```

Setelah dua perbaikan, muncul error baru: `mat1 and mat2 shapes cannot be multiplied`. Itu terjadi di layer linear classifier karena nilai
`in_features` sementara kita (`hidden_units * 0`) salah. Tetapi, berkat pencetakan bentuk di `forward`, kita bisa melihat bentuk sebelum
error tersebut.

## Trik menghitung `in_features`

Saya mereplikasi model sebisanya dengan informasi yang ada, tetapi sering tidak tahu bentuk keluaran sebelum layer terakhir. Triknya:
**lewatkan tensor dummy dengan bentuk data aslimu, lalu cetak bentuk di setiap langkah `forward`.**

Bentuk yang tercetak:

```text title="Output"
torch.Size([1, 10, 14, 14])
torch.Size([1, 10, 7, 7])
```

- Setelah `conv_block_1`: `[1, 10, 14, 14]`. 10 karena `out_channels=10`, dan 28 × 28 menjadi 14 × 14 oleh max pool.
- Setelah `conv_block_2`: `[1, 10, 7, 7]`. Dimampatkan lagi menjadi 7 × 7.

Keluaran blok kedua masuk ke classifier: terlebih dahulu `nn.Flatten()`, lalu `nn.Linear`. Layer linear mengharapkan **hasil flatten**
sebagai `in_features`. Jika kita ratakan `[1, 10, 7, 7]`, kita mendapat `10 × 7 × 7 = 490` fitur. (Pesan error tadi menyebut angka 490 dan 10
sebagai dimensi dalam yang tidak cocok. Perkalian matriks mensyaratkan dimensi dalam yang sama.)

Maka, `in_features` yang benar adalah `hidden_units * 7 * 7`:

```python
self.classifier = nn.Sequential(
    nn.Flatten(),
    nn.Linear(in_features=hidden_units * 7 * 7,  # hasil bentuk blok 2: 10 x 7 x 7
              out_features=output_shape)
)
```

Angka 7 × 7 berasal dari bentuk keluaran `conv_block_2`. Menghitungnya di muka agak sulit. Kamu bisa menghitungnya dengan tangan memakai rumus
tinggi/lebar keluaran dari dokumentasi `nn.Conv2d` (menggabungkan semua parameter), tetapi saya lebih suka menulis kode untuk
menghitungnya. *If in doubt, code it out.*

Setelah memperbaikinya dan menjalankan ulang pembuatan model, hasilnya:

```text title="Output"
torch.Size([1, 10, 14, 14])
torch.Size([1, 10, 7, 7])
torch.Size([1, 10])
```

Bentuk keluaran classifier adalah `[1, 10]`: satu nilai untuk setiap kelas. Sama seperti situs CNN Explainer yang punya 10 keluaran, kebetulan kita
juga punya 10 kelas. Angka ini bisa berapa pun (100, 30, 3) bergantung pada jumlah kelas.

Kita sudah mengetahui bentuk input dan output tiap layer. Setelah ini, kita lewatkan data sungguhan dan latih dengan `train_step` dan
`test_step`.

!!! tip "Pencetakan bentuk di forward"
    Pencetakan `x.shape` di `forward` hanya alat bantu debugging. Setelah `in_features` benar dan modelnya berjalan, hapus baris-baris
    `print` tersebut agar training tidak membanjiri output.

## Ringkasan

- Lewatkan tensor dummy berbentuk data aslimu untuk menguji model dan melihat bentuk di tiap tahap.
- Tiga error terbesar: shape, device, dan dtype mismatch.
- `in_features` classifier = hasil flatten keluaran blok terakhir: `hidden_units * 7 * 7 = 490` pada TinyVGG untuk gambar 28 × 28.
- Keluaran akhir `[1, 10]`: satu nilai per kelas.
