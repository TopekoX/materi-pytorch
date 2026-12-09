# Min dan Max Posisi

## Learning objectives

- Mencari **posisi** (indeks) nilai minimum dan maksimum dengan `argmin` dan `argmax`.

Kadang kita tidak butuh nilai minimum atau maksimumnya, melainkan **di mana** nilai itu berada.

```python
import torch

x = torch.arange(1, 100, 10)
x
```

```text title="Output"
tensor([ 1, 11, 21, 31, 41, 51, 61, 71, 81, 91])
```

## `argmin`

Mengembalikan indeks posisi nilai terkecil:

```python
x.argmin()
```

```text title="Output"
tensor(0)
```

Nilai terkecil ada di indeks 0, dan memang `x[0]` bernilai `1`.

## `argmax`

Mengembalikan indeks posisi nilai terbesar:

```python
x.argmax()
```

```text title="Output"
tensor(9)
```

Nilai terbesar ada di indeks 9, dan `x[9]` bernilai `91`.

## Kapan dipakai?

Untuk mencari nilainya saja cukup `min` atau `max`. Tetapi jika kamu hanya perlu tahu **di mana**
nilai itu muncul, gunakan `argmin` dan `argmax`. `argmax` terutama berguna nanti saat memakai fungsi
aktivasi *softmax*.

## Ringkasan

- `tensor.argmin()`: indeks nilai minimum.
- `tensor.argmax()`: indeks nilai maksimum.
