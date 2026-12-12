# Forward Method ViT

## Learning objectives

- Menyatukan persamaan 1 sampai 4 di metode `forward`.

`__init__` hanya menyiapkan bagian-bagian. **`forward`** menentukan urutan data melewatinya. Tambahkan ke dalam class `ViT`:

```python
    def forward(self, x):
        batch_size = x.shape[0]

        # Perluas class token sebanyak isi batch; -1 berarti dimensinya tetap
        class_token = self.class_embedding.expand(batch_size, -1, -1)

        x = self.patch_embedding(x)                 # persamaan 1
        x = torch.cat((class_token, x), dim=1)      # persamaan 1
        x = self.position_embedding + x             # persamaan 1
        x = self.embedding_dropout(x)               # Appendix B
        x = self.transformer_encoder(x)             # persamaan 2 dan 3
        x = self.classifier(x[:, 0])                # persamaan 4: hanya token ke-0
        return x
```

## Perubahan bentuk (contoh batch 32, 3 kelas)

| Baris | Bentuk hasil |
|---|---|
| input | `[32, 3, 224, 224]` |
| `patch_embedding` | `[32, 196, 768]` |
| `torch.cat` | `[32, 197, 768]` |
| `+ position_embedding` | `[32, 197, 768]` |
| `transformer_encoder` | `[32, 197, 768]` |
| `x[:, 0]` | `[32, 768]` |
| `classifier` | `[32, 3]` |

## Kenapa perlu `expand`?

Kita hanya membuat **satu** class token, padahal tiap gambar di batch memerlukannya:

```python
batch_size = 32
class_token_single = nn.Parameter(data=torch.randn(1, 1, 768))
class_token_expanded = class_token_single.expand(batch_size, -1, -1)

print(class_token_single.shape)
print(class_token_expanded.shape)
```

```text title="Output"
torch.Size([1, 1, 768])
torch.Size([32, 1, 768])
```

`expand` tidak menciptakan token baru yang berbeda; ia memakai token yang sama untuk semua gambar. Ukuran batch diambil dari `x`, jadi kode jalan untuk batch 32 maupun 4096.

## Membuat instance

```python
vit = ViT()
vit
```

## Latihan

Lewatkan data ke model dan periksa bentuk outputnya.

## Ringkasan

- `forward` menjalankan persamaan 1 sampai 4 secara berurutan.
- `x[:, 0]` mengambil class token dari setiap gambar.
