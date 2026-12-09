# Perkalian Matriks (2)

## Learning objectives

- Mengetahui dua aturan utama perkalian matriks.
- Mengenali *shape error*, salah satu error paling umum di deep learning.

Perkalian matriks di materi sebelumnya berhasil karena tensornya sederhana. Pada tensor yang lebih besar,
kamu bisa menemui salah satu error paling umum di deep learning: **shape error**.

!!! tip "Operator `@`"
    Selain `torch.matmul`, ada operator `@` untuk perkalian matriks: `tensor @ tensor` menghasilkan
    hasil yang sama dengan `torch.matmul(tensor, tensor)`. Namun `torch.matmul` lebih disarankan karena lebih jelas,
    sedangkan `@` lebih jarang dijumpai dan bisa membingungkan.

## Dua aturan utama

![Dua aturan perkalian matriks](../assets/images/matmul-rules.svg)

1. **Dimensi dalam (*inner dimensions*) harus sama.**
2. **Matriks hasil berbentuk dimensi luar (*outer dimensions*).**

## Aturan 1: dimensi dalam harus sama

Dimensi dalam adalah dimensi terakhir tensor pertama dan dimensi pertama tensor kedua.

```python
import torch

torch.matmul(torch.rand(3, 2), torch.rand(3, 2))
```

Ini **error**, karena dimensi dalamnya (2 dan 3) tidak sama:

```
RuntimeError: mat1 and mat2 shapes cannot be multiplied (3x2 and 3x2)
```

Dua kombinasi ini berhasil karena dimensi dalamnya cocok:

```python
print(torch.matmul(torch.rand(3, 2), torch.rand(2, 3)).shape)   # (3, 2) @ (2, 3)
print(torch.matmul(torch.rand(2, 3), torch.rand(3, 2)).shape)   # (2, 3) @ (3, 2)
```

```text title="Output"
torch.Size([3, 3])
torch.Size([2, 2])
```

Isinya acak, tetapi bentuk hasilnya pasti.

## Aturan 2: hasilnya berbentuk dimensi luar

```python
torch.matmul(torch.rand(3, 2), torch.rand(2, 3)).shape
```

```text title="Output"
torch.Size([3, 3])
```

```python
torch.matmul(torch.rand(2, 3), torch.rand(3, 2)).shape
```

```text title="Output"
torch.Size([2, 2])
```

Angka dalamnya bisa berapa pun, selama cocok. Contohnya `(3, 10) @ (10, 3)` menghasilkan `(3, 3)`,
dan `(10, 10) @ (10, 10)` menghasilkan `(10, 10)`.

Jika dimensi dalamnya tidak cocok, misalnya `(10, 10) @ (7, 10)`... atau dengan kata lain 10 dan 7,
perkalian tidak bisa dilakukan dan muncul error. Setelah angkanya dibuat sama (10 dan 10), hasilnya
`(10, 10)`.

## Latihan

Coba berbagai ukuran di situs visualisasi perkalian matriks (misalnya `matrixmultiplication.xyz`):
ganti angkanya, lalu perhatikan apa yang terjadi. Di materi berikutnya kita akan mereplikasi hal yang sama
dengan kode PyTorch.

## Ringkasan

- Aturan 1: dimensi dalam harus sama.
- Aturan 2: hasil perkalian berbentuk dimensi luar.
- Jika muncul error "shapes cannot be multiplied", periksa dua aturan ini.
