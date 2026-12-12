# Blok MLP

## Learning objectives

- Mengubah persamaan 3 menjadi kode.

## Hyperparameter

- `embedding_dim = 768` dari Table 1.
- `mlp_size = 3072` dari Table 1: jumlah hidden unit di MLP.
- `dropout = 0.1` dari Table 3, untuk ViT-B/16.

## Kodenya

```python
class MLPBlock(nn.Module):
    """Blok multilayer perceptron dengan LayerNorm (MLP block)."""
    def __init__(self,
                 embedding_dim: int = 768,   # Table 1
                 mlp_size: int = 3072,       # Table 1
                 dropout: float = 0.1):      # Table 3
        super().__init__()

        self.layer_norm = nn.LayerNorm(normalized_shape=embedding_dim)

        self.mlp = nn.Sequential(
            nn.Linear(in_features=embedding_dim, out_features=mlp_size),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(in_features=mlp_size, out_features=embedding_dim),
            nn.Dropout(p=dropout)
        )

    def forward(self, x):
        x = self.layer_norm(x)
        x = self.mlp(x)
        return x
```

- `nn.Sequential` menjalankan layer di dalamnya **berurutan**, sehingga `forward` menjadi singkat.
- `p=dropout` adalah peluang sebuah nilai dimatikan, di sini 10%.

## Melebar lalu menyempit

```text
768  →  Linear  →  3072  →  GELU, Dropout  →  Linear  →  768  →  Dropout
```

Layer pertama **memperlebar** dimensi agar model punya ruang menangkap lebih banyak informasi. Layer kedua **mengembalikannya** ke 768, sehingga bisa dijumlahkan dengan input.

Aturan penting: `in_features` sebuah layer harus sama dengan `out_features` layer sebelumnya. Kalau tidak, muncul error ketidakcocokan bentuk.

## Uji bentuk

Untuk sementara kita masukkan output blok MSA. Ini belum urutan yang lengkap karena residual connection belum ada; tujuannya hanya memeriksa bentuk.

```python
mlp_block = MLPBlock(embedding_dim=768, mlp_size=3072, dropout=0.1)

patched_image_through_mlp_block = mlp_block(patched_image_through_msa_block)
print(f"Input: {patched_image_through_msa_block.shape}")
print(f"Output: {patched_image_through_mlp_block.shape}")
```

```text title="Output"
Input: torch.Size([1, 197, 768])
Output: torch.Size([1, 197, 768])
```

## Ringkasan

- MLP block melebarkan lalu menyempitkan: 768 → 3072 → 768.
- Bentuk input dan output sama.
