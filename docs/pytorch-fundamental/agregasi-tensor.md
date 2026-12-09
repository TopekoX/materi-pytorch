# Agregasi Tensor

## Learning objectives

- Mencari nilai minimum, maksimum, rata-rata, dan jumlah dari sebuah tensor.
- Mengenali error tipe data pada `torch.mean`.

**Agregasi tensor** berarti mengubah banyak angka menjadi sedikit angka, misalnya mencari min, max, mean, atau sum.
Sebuah tensor dengan sembilan elemen bisa diringkas menjadi satu nilai, itulah sebabnya disebut agregasi.

## Membuat tensor

```python
import torch

x = torch.arange(0, 100, 10)
x
```

```text title="Output"
tensor([ 0, 10, 20, 30, 40, 50, 60, 70, 80, 90])
```

## Minimum dan maksimum

```python
torch.min(x), x.min()
```

```text title="Output"
(tensor(0), tensor(0))
```

```python
torch.max(x), x.max()
```

```text title="Output"
(tensor(90), tensor(90))
```

## Rata-rata (mean)

```python
torch.mean(x)
```

Ini **error**:

```
RuntimeError: mean(): input dtype should be either floating point or complex dtypes. Got Long instead.
```

Tensor `x` bertipe `torch.int64` (*long*), dan `torch.mean` tidak bisa bekerja pada tipe itu. Ini salah satu
contoh error "tensor tidak bertipe data yang benar". Dokumentasinya tidak menyebutkan tipe input yang
dibutuhkan, jadi hal seperti ini baru ketahuan saat menulis kode. Solusinya: ubah dulu ke `float32`.

```python
torch.mean(x.type(torch.float32)), x.type(torch.float32).mean()
```

```text title="Output"
(tensor(45.), tensor(45.))
```

!!! note
    `torch.mean` membutuhkan tensor bertipe float (misalnya `float32`).

## Jumlah (sum)

```python
torch.sum(x), x.sum()
```

```text title="Output"
(tensor(450), tensor(450))
```

## `torch.fungsi(x)` atau `x.fungsi()`?

Keduanya memanggil fungsi yang sama di balik layar. Pilih gaya yang kamu sukai dan konsisten memakainya.

## Latihan

Cari tahu bagaimana mendapatkan **posisi** (indeks) nilai minimum dan maksimum dari tensor ini. Petunjuk:
`torch.argmin` dan `torch.argmax`. Dibahas di materi berikutnya.

## Ringkasan

- `min`, `max`, `mean`, dan `sum` meringkas tensor menjadi satu nilai.
- `mean` butuh tensor float. Ubah dulu dengan `.type(torch.float32)` jika tensornya integer.
