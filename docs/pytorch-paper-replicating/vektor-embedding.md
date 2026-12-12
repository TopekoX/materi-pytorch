# Melihat Vektor Embedding

## Learning objectives

- Memvisualisasikan satu irisan embedding yang sudah diratakan.

## Mengambil satu irisan

Tensor kita berbentuk `[1, 196, 768]`. Kita ambil **satu** dari 768 dimensi embedding, untuk seluruh 196 patch:

```python
# Indeks: [batch, jumlah_patch, embedding_dim]
single_flattened_feature_map = image_out_of_conv_flattened_reshaped[:, :, 0]

plt.figure(figsize=(22, 22))
plt.imshow(single_flattened_feature_map.detach().numpy())
plt.title(f"Flattened feature map shape: {single_flattened_feature_map.shape}")
plt.axis(False);
```

- `:` pertama: semua batch.
- `:` kedua: semua 196 patch.
- `0`: hanya dimensi embedding pertama.

```python
single_flattened_feature_map.requires_grad, single_flattened_feature_map.shape
```

```text title="Output"
(True, torch.Size([1, 196]))
```

## Apa yang terlihat?

Hanya deretan kotak berwarna, tidak secantik ilustrasi di paper. Ini normal: angka-angka ini masih berasal dari bobot acak. Selama training, nilainya diperbarui agar mewakili gambar dengan lebih baik.
Seberapa bagus sebuah model sangat bergantung pada **seberapa bagus representasi (embedding) datanya**.

## Posisi kita sekarang

Bagian **patch embedding** dari persamaan 1 sudah jadi. Yang belum: **class token** dan **position embedding**.
Sebelum itu, langkah-langkah yang masih terpencar akan dibungkus menjadi satu layer.

## Latihan

Bungkus konvolusi, flatten, dan permute dalam satu `nn.Module`.

## Ringkasan

- Satu irisan embedding untuk 196 patch berbentuk `[1, 196]`.
- Nilainya bisa dipelajari.
