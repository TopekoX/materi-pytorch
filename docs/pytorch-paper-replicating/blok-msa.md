# Blok MSA

## Learning objectives

- Mengubah persamaan 2 menjadi kode.
- Memahami argumen `nn.MultiheadAttention`.

## Menentukan hyperparameter

- `embedding_dim = 768`: hidden size D, Table 1.
- `num_heads = 12`: jumlah head, Table 1.
- `attn_dropout = 0`: Appendix B menyebut dropout dipasang setelah setiap layer dense **kecuali** proyeksi qkv, jadi attention tidak memakai dropout. Parameternya tetap disediakan bila ingin dicoba.

!!! info "Istilah: dropout"
    **Dropout** secara acak mematikan sebagian koneksi saat training agar model tidak terlalu bergantung pada koneksi tertentu. Ini membantu mencegah overfitting.

## Kodenya

```python
class MultiheadSelfAttentionBlock(nn.Module):
    """Blok multi-head self-attention (MSA block)."""
    def __init__(self,
                 embedding_dim: int = 768,   # D dari Table 1
                 num_heads: int = 12,        # Heads dari Table 1
                 attn_dropout: float = 0):
        super().__init__()

        self.layer_norm = nn.LayerNorm(normalized_shape=embedding_dim)

        self.multihead_attn = nn.MultiheadAttention(embed_dim=embedding_dim,
                                                    num_heads=num_heads,
                                                    dropout=attn_dropout,
                                                    batch_first=True)

    def forward(self, x):
        x = self.layer_norm(x)
        attn_output, _ = self.multihead_attn(query=x,
                                             key=x,
                                             value=x,
                                             need_weights=False)
        return attn_output
```

## Penjelasan baris penting

**`batch_first=True`.** Bawaannya `False`, artinya PyTorch mengharapkan urutan `[sequence, batch, feature]`. Data kita `[batch, sequence, feature]`:

| Istilah PyTorch | Pada ViT |
|---|---|
| batch | jumlah gambar |
| sequence | jumlah patch (197) |
| feature | dimensi embedding (768) |

Nama berbeda untuk hal yang sama sangat umum di deep learning.

**`query=x, key=x, value=x`.** Tensor yang sama diberikan tiga kali. Inilah *self*-attention.

**`attn_output, _ =`.** Layer mengembalikan dua hal: hasil attention dan bobot attention. Garis bawah `_` berarti nilai kedua diabaikan, dan `need_weights=False` membuat bobotnya tidak dihitung untuk dikembalikan.

Urutannya mengikuti persamaan 2: **LN dulu**, lalu MSA. Residual connection belum ada di sini; akan dipasang saat menyusun encoder.

## Ringkasan

- MSA block = LayerNorm + `nn.MultiheadAttention`.
- `batch_first=True` menyesuaikan urutan dimensi data kita.
