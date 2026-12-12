# Meratakan Feature Map

## Learning objectives

- Mengubah feature map menjadi urutan patch embedding.

## Kenapa harus diratakan?

Transformer dirancang untuk bekerja dengan **urutan vektor**, seperti kalimat yang berisi urutan kata. Feature map kita masih berbentuk kotak 14 x 14.
Jadi kotak itu dijajarkan baris demi baris: baris pertama, disambung baris kedua, dan seterusnya, sampai menjadi deretan 196.

## Flatten

Kita pernah memakai `nn.Flatten`, tetapi kali ini perlu menentukan dimensi **awal** dan **akhir** yang diratakan, agar dimensi batch dan embedding tidak ikut.

Nomor dimensi dari `[1, 768, 14, 14]`:

| Nomor | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| Arti | batch | embedding | tinggi | lebar |

```python
flatten = nn.Flatten(start_dim=2,   # mulai dari tinggi
                     end_dim=3)     # sampai lebar

image_out_of_conv = conv2d(image.unsqueeze(0))
image_out_of_conv_flattened = flatten(image_out_of_conv)
print(image_out_of_conv_flattened.shape)
```

```text title="Output"
torch.Size([1, 768, 196])
```

## Menukar urutan dimensi

Yang kita mau adalah `[batch, jumlah_patch, embedding_dim]`: urutan berisi 196 elemen, tiap elemen 768 angka. Sekarang posisinya masih terbalik, jadi dua dimensi terakhir ditukar:

```python
image_out_of_conv_flattened_reshaped = image_out_of_conv_flattened.permute(0, 2, 1)
print(image_out_of_conv_flattened_reshaped.shape)
```

```text title="Output"
torch.Size([1, 196, 768])
```

`permute(0, 2, 1)` artinya: dimensi 0 tetap, lalu dimensi 2, lalu dimensi 1.

Perjalanan lengkapnya:

```text
[1, 3, 224, 224]  gambar
[1, 768, 14, 14]  setelah conv2d
[1, 768, 196]     setelah flatten
[1, 196, 768]     setelah permute
```

Gambar 2D sudah menjadi urutan 1D patch embedding, format input yang diharapkan Transformer encoder.

## Latihan

Gabungkan konvolusi dan flatten menjadi **satu layer** PyTorch yang bisa menerima batch gambar.

## Ringkasan

- `Flatten(start_dim=2, end_dim=3)` menggabungkan tinggi dan lebar.
- `permute(0, 2, 1)` menaruh jumlah patch sebelum embedding.
