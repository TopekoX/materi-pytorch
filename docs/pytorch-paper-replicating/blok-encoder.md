# Blok Transformer Encoder

## Learning objectives

- Menggabungkan persamaan 2 dan 3.
- Meringkas block dengan `torchinfo`.

## Kodenya

Karena persamaan 2 dan 3 sudah jadi class, sekarang tinggal dirakit.

```python
class TransformerEncoderBlock(nn.Module):
    """Satu block Transformer encoder."""
    def __init__(self,
                 embedding_dim: int = 768,    # Table 1
                 num_heads: int = 12,         # Table 1
                 mlp_size: int = 3072,        # Table 1
                 mlp_dropout: float = 0.1,    # Table 3
                 attn_dropout: float = 0):
        super().__init__()

        # Persamaan 2
        self.msa_block = MultiheadSelfAttentionBlock(embedding_dim=embedding_dim,
                                                     num_heads=num_heads,
                                                     attn_dropout=attn_dropout)
        # Persamaan 3
        self.mlp_block = MLPBlock(embedding_dim=embedding_dim,
                                  mlp_size=mlp_size,
                                  dropout=mlp_dropout)

    def forward(self, x):
        x = self.msa_block(x) + x   # residual connection
        x = self.mlp_block(x) + x   # residual connection
        return x
```

Residual connection cukup dengan `+ x`. Teknik ini dipopulerkan oleh arsitektur **ResNet** (*residual network*).

## Ringkasan model

```python
transformer_encoder_block = TransformerEncoderBlock()

summary(model=transformer_encoder_block,
        input_size=(1, 197, 768),
        col_names=["input_size", "output_size", "num_params", "trainable"],
        col_width=20,
        row_settings=["var_names"])
```

| Argumen | Arti |
|---|---|
| `input_size` | `(batch, jumlah_patch, embedding)`. Bukan ukuran gambar, karena encoder menerima hasil patch embedding |
| `col_names` | Kolom yang ditampilkan |
| `row_settings=["var_names"]` | Menampilkan nama variabel tiap layer |

Dari ringkasan terlihat dimensi melebar ke 3072 di dalam MLP lalu kembali, dan outputnya tetap `[1, 197, 768]`.

## Dari mana jumlah parameternya?

| Bagian | Parameter |
|---|---|
| MSA block (LayerNorm + attention) | 2.363.904 |
| MLP block (LayerNorm + dua linear) | 4.723.968 |
| **Total satu block** | **7.087.872** |

Lebih dari 7 juta parameter hanya untuk **satu** block, dan ViT-Base menumpuk 12 block.

## Ringkasan

- Satu block encoder = 7.087.872 parameter.
- Bentuk input dan output sama, sehingga block bisa ditumpuk.
