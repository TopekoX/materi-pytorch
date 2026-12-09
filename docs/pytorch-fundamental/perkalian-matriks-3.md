# Perkalian Matriks (3)

## Learning objectives

- Mengatasi shape error pada perkalian matriks dengan **transpose**.
- Memakai `torch.mm` sebagai alias `torch.matmul`.

Neural network tersusun dari banyak operasi perkalian matriks, jadi jika ada bentuk tensor yang tidak cocok
di suatu tempat, kamu hampir pasti akan menemui shape error. Mari lihat cara mengatasinya.

## Dua tensor contoh

```python
import torch

tensor_A = torch.tensor([[1, 2],
                         [3, 4],
                         [5, 6]])

tensor_B = torch.tensor([[7, 10],
                         [8, 11],
                         [9, 12]])

tensor_A.shape, tensor_B.shape
```

```text title="Output"
(torch.Size([3, 2]), torch.Size([3, 2]))
```

`torch.mm` adalah alias untuk `torch.matmul`: hasilnya sama, hanya lebih singkat (perkalian matriks begitu
umum sampai PyTorch menyediakan versi pendeknya). Di sini tetap dipakai `torch.matmul` karena lebih jelas.

```python
torch.matmul(tensor_A, tensor_B)
```

```text title="Output"
RuntimeError: mat1 and mat2 shapes cannot be multiplied (3x2 and 3x2)
```

Kedua tensor berbentuk `torch.Size([3, 2])`, jadi dimensi dalamnya (2 dan 3) tidak cocok.
Tensornya sudah ada, jadi bagaimana mengubah bentuknya? Jawabannya: **transpose**.

## Transpose

Transpose menukar sumbu atau dimensi sebuah tensor. Gunakan `.T`:

```python
tensor_B
```

```text title="Output"
tensor([[ 7, 10],
        [ 8, 11],
        [ 9, 12]])
```

```python
tensor_B.T
```

```text title="Output"
tensor([[ 7,  8,  9],
        [10, 11, 12]])
```

Bentuknya berubah dari `torch.Size([3, 2])` menjadi `torch.Size([2, 3])`. Elemennya tetap sama, hanya
disusun ulang.

![Transpose lalu perkalian matriks](../assets/images/matmul-transpose.svg)

## Perkalian matriks setelah transpose

```python
torch.matmul(tensor_A, tensor_B.T)
```

```text title="Output"
tensor([[ 27,  30,  33],
        [ 61,  68,  75],
        [ 95, 106, 117]])
```

Aturan 1 terpenuhi: `(3, 2) @ (2, 3)` punya dimensi dalam yang sama. Aturan 2: hasilnya berbentuk dimensi
luar, yaitu `(3, 3)`.

### Menelusuri langkahnya

```python
print(f"Original shapes: tensor_A = {tensor_A.shape}, tensor_B = {tensor_B.shape}\n")
print(f"New shapes: tensor_A = {tensor_A.shape} (same as above), tensor_B.T = {tensor_B.T.shape}\n")
print(f"Multiplying: {tensor_A.shape} * {tensor_B.T.shape} <- inner dimensions must match\n")
print("Output:\n")
output = torch.matmul(tensor_A, tensor_B.T)
print(output)
print(f"\nOutput shape: {output.shape}")
```

```text title="Output"
Original shapes: tensor_A = torch.Size([3, 2]), tensor_B = torch.Size([3, 2])

New shapes: tensor_A = torch.Size([3, 2]) (same as above), tensor_B.T = torch.Size([2, 3])

Multiplying: torch.Size([3, 2]) * torch.Size([2, 3]) <- inner dimensions must match

Output:

tensor([[ 27,  30,  33],
        [ 61,  68,  75],
        [ 95, 106, 117]])

Output shape: torch.Size([3, 3])
```

Contoh angka pertama: `1 x 7 + 2 x 10 = 27`. Elemen berikutnya: `1 x 8 + 2 x 11 = 30`, lalu
`1 x 9 + 2 x 12 = 33`, dan seterusnya untuk baris-baris lain.

## Latihan

- Coba transpose `tensor_A` (bukan `tensor_B`) dan lihat apa yang terjadi.
- Buat tensor sendiri dengan bentuk berbeda, kalikan, dan buat error sendiri.
- Visualisasikan perkalian yang sama di situs visualisasi perkalian matriks (`matrixmultiplication.xyz`).
  Catatan: matriks kanan yang diisikan ke situs itu sudah dalam bentuk transpose.

## Ringkasan

- Shape error pada perkalian matriks bisa diatasi dengan transpose (`.T`).
- Transpose menukar dimensi tanpa mengubah elemen.
- `torch.mm` adalah alias `torch.matmul`.
