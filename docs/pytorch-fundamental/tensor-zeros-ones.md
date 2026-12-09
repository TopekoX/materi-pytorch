# Tensor Zeros dan Ones

## Learning objectives

- Membuat tensor berisi nol dengan `torch.zeros` dan berisi satu dengan `torch.ones`.
- Mengetahui tipe data bawaan tensor.

## Parameter `size`

Pada `torch.rand` kita bisa memberi ukuran langsung atau lewat parameter `size` berupa tuple.
Keduanya menghasilkan tensor dengan bentuk yang sama:

```python
import torch

torch.rand(3, 3).shape, torch.rand(size=(3, 3)).shape
```

```text title="Output"
(torch.Size([3, 3]), torch.Size([3, 3]))
```

Isi tensornya angka acak (berbeda tiap eksekusi), tetapi bentuknya selalu `3 x 3`.

## Tensor berisi nol

Kadang kita butuh tensor yang bukan berisi angka acak, melainkan **semuanya nol**. Ini berguna misalnya
untuk membuat *mask* (topeng). Idenya: jika angka dikalikan nol, hasilnya nol.

```python
zeros = torch.zeros(size=(3, 4))
zeros
```

```text title="Output"
tensor([[0., 0., 0., 0.],
        [0., 0., 0., 0.],
        [0., 0., 0., 0.]])
```

Misalkan kita punya tensor acak dan ingin "mengabaikan" angka-angka di kolom tertentu.
Kita bisa membuat tensor nol di kolom itu lalu mengalikannya dengan tensor target. Hasilnya, angka
di kolom itu menjadi nol. Pada model, ini seperti berkata: "abaikan angka-angka di sini karena sudah
dinolkan."

```python
random_tensor = torch.rand(3, 4)
zeros * random_tensor
```

```text title="Output"
tensor([[0., 0., 0., 0.],
        [0., 0., 0., 0.],
        [0., 0., 0., 0.]])
```

## Tensor berisi satu

```python
ones = torch.ones(size=(3, 4))
ones
```

```text title="Output"
tensor([[1., 1., 1., 1.],
        [1., 1., 1., 1.],
        [1., 1., 1., 1.]])
```

## Tipe data bawaan (`dtype`)

```python
ones.dtype
```

```text title="Output"
torch.float32
```

Tipe data bawaan adalah `torch.float32`. Sejak awal, semua tensor yang kita buat adalah `float32`,
kecuali tipe datanya kita tentukan sendiri (akan dibahas nanti).

!!! note "Mana yang lebih sering dipakai?"
    Ada banyak cara membuat tensor. Tensor acak mungkin yang paling umum, dan `zeros` lebih sering dijumpai
    daripada `ones`. Tetap kenali keduanya karena kamu mungkin menemukannya di lapangan.

## Latihan

Buat tensor berisi nol dan tensor berisi satu dengan ukuran sesukamu.

## Ringkasan

- `torch.zeros(size=...)` membuat tensor berisi nol (berguna untuk mask), `torch.ones(size=...)` berisi satu.
- Tipe data bawaan tensor adalah `torch.float32`.
