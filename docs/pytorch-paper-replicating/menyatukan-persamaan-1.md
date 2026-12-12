# Menyatukan Persamaan 1

## Learning objectives

- Menjalankan seluruh persamaan 1 dalam satu sel.

Semua potongan sudah dibuat satu per satu. Menaruhnya dalam satu sel membantu melihat alurnya dari ujung ke ujung.

```python
set_seeds()

# 1. Ukuran patch
patch_size = 16

# 2. Bentuk gambar asli
print(f"Image tensor shape: {image.shape}")
height, width = image.shape[1], image.shape[2]

# 3. Tambah dimensi batch
x = image.unsqueeze(0)
print(f"Input image with batch dimension shape: {x.shape}")

# 4. Layer patch embedding
patch_embedding_layer = PatchEmbedding(in_channels=3,
                                       patch_size=patch_size,
                                       embedding_dim=768)

# 5. Buat patch embedding
patch_embedding = patch_embedding_layer(x)
print(f"Patch embedding shape: {patch_embedding.shape}")

# 6. Class token
batch_size = patch_embedding.shape[0]
embedding_dimension = patch_embedding.shape[-1]
class_token = nn.Parameter(torch.ones(batch_size, 1, embedding_dimension),
                           requires_grad=True)
print(f"Class token embedding shape: {class_token.shape}")

# 7. Taruh class token di depan
patch_embedding_class_token = torch.cat((class_token, patch_embedding), dim=1)
print(f"Patch embedding with class token shape: {patch_embedding_class_token.shape}")

# 8. Position embedding
number_of_patches = int((height * width) / patch_size**2)
position_embedding = nn.Parameter(torch.ones(1, number_of_patches+1, embedding_dimension),
                                  requires_grad=True)

# 9. Jumlahkan
patch_and_position_embedding = patch_embedding_class_token + position_embedding
print(f"Patch and position embedding shape: {patch_and_position_embedding.shape}")
```

```text title="Output"
Image tensor shape: torch.Size([3, 224, 224])
Input image with batch dimension shape: torch.Size([1, 3, 224, 224])
Patch embedding shape: torch.Size([1, 196, 768])
Class token embedding shape: torch.Size([1, 1, 768])
Patch embedding with class token shape: torch.Size([1, 197, 768])
Patch and position embedding shape: torch.Size([1, 197, 768])
```

## Membaca perjalanannya

| Tahap | Bentuk | Yang terjadi |
|---|---|---|
| Gambar | `[3, 224, 224]` | Data asli |
| Batch | `[1, 3, 224, 224]` | Ditambah dimensi batch |
| Patch embedding | `[1, 196, 768]` | 196 patch, masing-masing 768 angka |
| Class token | `[1, 197, 768]` | Satu token di depan |
| Position embedding | `[1, 197, 768]` | Informasi posisi dijumlahkan |

Pemeriksaan bentuk di tiap langkah adalah kebiasaan yang sangat membantu menemukan kesalahan.

## Latihan

Masukkan pembuatan class token dan position embedding ke dalam class `PatchEmbedding`.

## Ringkasan

- Persamaan 1 selesai: `[1, 3, 224, 224]` menjadi `[1, 197, 768]`.
- Berikutnya persamaan 2.
