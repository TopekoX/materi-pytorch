# Position Embedding

## Learning objectives

- Menambahkan position embedding ke urutan patch.

## Masalah: posisi hilang

Setelah gambar diratakan menjadi urutan, model tidak otomatis tahu bahwa patch tertentu bersebelahan dengan patch lain. **Position embedding** adalah angka yang bisa dipelajari untuk tiap posisi,
dengan harapan model memahami susunan asli gambar.

Ukurannya \(\mathbf{E}_{pos} \in \mathbb{R}^{(N+1) \times D}\): satu vektor untuk tiap patch, ditambah satu untuk class token.
Paper memakai versi 1D yang bisa dipelajari (detail tambahan di Appendix D.4).

## Kodenya

```python
number_of_patches = int((height * width) / patch_size**2)
embedding_dimension = patch_embedded_image_with_class_embedding.shape[-1]

# torch.ones untuk demonstrasi
position_embedding = nn.Parameter(torch.ones(1,
                                             number_of_patches+1,
                                             embedding_dimension),
                                  requires_grad=True)
print(position_embedding.shape)
```

```text title="Output"
torch.Size([1, 197, 768])
```

Ukuran dimensi pertama 1: posisi berlaku sama untuk semua gambar, dan PyTorch otomatis memakainya ulang untuk tiap gambar di batch (*broadcasting*).

Bedanya dengan class token: class token hanya satu vektor, sedangkan position embedding membentang **di seluruh urutan**.

## Menjumlahkan

```python
patch_and_position_embedding = patch_embedded_image_with_class_embedding + position_embedding
print(patch_and_position_embedding.shape)
```

```text title="Output"
torch.Size([1, 197, 768])
```

Perhatikan bedanya:

| Operasi | Dipakai untuk | Bentuk |
|---|---|---|
| `torch.cat` | Class token | Urutan bertambah panjang (196 → 197) |
| `+` | Position embedding | Tetap 197 |

Karena posisi berisi angka 1, setiap nilai bertambah 1. Pada model sebenarnya angkanya acak lalu dipelajari.

## Ringkasan

- Position embedding berukuran `[1, N+1, D]`.
- Ia **dijumlahkan**, bukan disambung.
