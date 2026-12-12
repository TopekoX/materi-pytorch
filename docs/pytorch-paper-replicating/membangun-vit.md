# Menyusun Kelas ViT

## Learning objectives

- Menyiapkan semua bagian ViT di metode `__init__`.

## Mengumpulkan potongan

| Potongan | Sudah dibuat? |
|---|---|
| Patch embedding (persamaan 1) | Ya, `PatchEmbedding` |
| Class token dan position embedding | Ya, `nn.Parameter` |
| Encoder (persamaan 2 dan 3) | Ya, `TransformerEncoderBlock` |
| MLP head (persamaan 4) | Belum, tetapi mudah: LayerNorm + linear |

## Kodenya

```python
class ViT(nn.Module):
    """Vision Transformer dengan bawaan hyperparameter ViT-Base."""
    def __init__(self,
                 img_size: int = 224,                 # Table 3
                 in_channels: int = 3,
                 patch_size: int = 16,
                 num_transformer_layers: int = 12,    # Table 1
                 embedding_dim: int = 768,            # Table 1
                 mlp_size: int = 3072,                # Table 1
                 num_heads: int = 12,                 # Table 1
                 attn_dropout: float = 0,
                 mlp_dropout: float = 0.1,
                 embedding_dropout: float = 0.1,
                 num_classes: int = 1000):            # ImageNet
        super().__init__()

        assert img_size % patch_size == 0, f"Image size must be divisible by patch size, image size: {img_size}, patch size: {patch_size}."

        self.num_patches = (img_size * img_size) // patch_size**2

        # Class token dan position embedding (persamaan 1)
        self.class_embedding = nn.Parameter(data=torch.randn(1, 1, embedding_dim),
                                            requires_grad=True)
        self.position_embedding = nn.Parameter(data=torch.randn(1, self.num_patches+1, embedding_dim),
                                               requires_grad=True)

        self.embedding_dropout = nn.Dropout(p=embedding_dropout)

        self.patch_embedding = PatchEmbedding(in_channels=in_channels,
                                              patch_size=patch_size,
                                              embedding_dim=embedding_dim)

        # Tumpuk block encoder (persamaan 2 dan 3)
        self.transformer_encoder = nn.Sequential(*[
            TransformerEncoderBlock(embedding_dim=embedding_dim,
                                    num_heads=num_heads,
                                    mlp_size=mlp_size,
                                    mlp_dropout=mlp_dropout)
            for _ in range(num_transformer_layers)])

        # MLP head (persamaan 4)
        self.classifier = nn.Sequential(
            nn.LayerNorm(normalized_shape=embedding_dim),
            nn.Linear(in_features=embedding_dim, out_features=num_classes))
```

## Hal yang perlu diperhatikan

- **Parameter di `__init__` mengikuti paper** sebagai nilai bawaan, tetapi bisa diganti untuk varian lain.
- **`//`** adalah pembagian bilangan bulat: `(224 * 224) // 16**2` menghasilkan 196.
- **`torch.randn`** mengisi angka acak. Demonstrasi sebelumnya memakai `ones`, model sebenarnya memulai dari acak lalu dioptimasi.
- **`num_classes=1000`** karena model asli dilatih pada ImageNet. Untuk proyek kita nanti 3.
- **Embedding dropout**: detail lain di Appendix B, dropout dipasang langsung setelah position embedding ditambahkan.

## Menumpuk 12 block

```python
nn.Sequential(*[TransformerEncoderBlock(...) for _ in range(num_transformer_layers)])
```

1. `[... for _ in range(12)]` adalah *list comprehension* yang membuat 12 block. `_` dipakai karena nomor urutnya tidak diperlukan.
2. `*` membongkar list itu menjadi 12 argumen terpisah.
3. `nn.Sequential` menjalankannya berurutan.

Tiap block punya bobotnya sendiri.

## Latihan

Tulis metode `forward` yang memakai semua bagian ini.

## Ringkasan

- ViT berisi class token, position embedding, patch embedding, tumpukan encoder, dan classifier.
