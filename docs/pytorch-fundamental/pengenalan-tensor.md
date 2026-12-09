# Pengenalan Tensor

## Learning objectives

- Membuat scalar, vector, matrix, dan tensor dengan `torch.tensor`.
- Memeriksa jumlah dimensi (`ndim`) dan bentuk (`shape`).
- Mengambil elemen dengan indexing.

!!! tip "Cara mengikuti"
    Buka dua jendela berdampingan: materi di satu sisi dan notebook Colab-mu sendiri di sisi lain.
    Tulis kode yang sama di notebook-mu, dan jika tersangkut, bandingkan dengan notebook rujukan.

Tensor adalah blok bangunan utama deep learning. Pada materi ini, tensor adalah cara merepresentasikan
data, terutama data **numerik multidimensi**, di mana angka-angkanya mewakili sesuatu yang lain.

```python
import torch
print(torch.__version__)
```

Walau hampir semuanya disebut tensor di PyTorch, ada beberapa nama tradisional yang perlu dikenal.

![Scalar, vector, matrix, tensor](../assets/images/tensor-dimensions.svg)

## Scalar

Scalar adalah satu angka tunggal, tanpa dimensi.

```python
scalar = torch.tensor(7)
scalar
```

```text title="Output"
tensor(7)
```

```python
scalar.ndim   # jumlah dimensi
```

```text title="Output"
0
```

Untuk mengambil angkanya sebagai bilangan bulat Python biasa, pakai `.item()`:

```python
scalar.item()
```

```text title="Output"
7
```

!!! info "Dokumentasi"
    `torch.Tensor` kemungkinan class yang paling sering dipakai di PyTorch (selain `torch.nn`).
    Hampir semua hal di PyTorch berjalan di atas `torch.Tensor`. Sebaiknya baca dokumentasinya
    sekitar 10 menit setelah beberapa materi.

## Vector

Vector biasanya punya **magnitudo dan arah**. Cara mudah mengingatnya: vector biasanya
punya **lebih dari satu angka**.

```python
vector = torch.tensor([7, 7])
vector.ndim
```

```text title="Output"
1
```

```python
vector.shape
```

```text title="Output"
torch.Size([2])
```

Vector punya **satu dimensi**, tetapi **bentuknya** (*shape*) adalah 2, yaitu dua elemen.

!!! note "Cara mengingat jumlah dimensi"
    Jumlah dimensi sama dengan jumlah **pasang kurung siku** penutup (`]`) di sisi luar.
    Vector punya satu pasang, sehingga `ndim` = 1.

## Matrix

Matrix punya dua pasang kurung siku, sehingga `ndim` = 2. (Nama variabelnya huruf kapital karena
biasanya matrix dan tensor ditulis dengan huruf kapital.)

```python
MATRIX = torch.tensor([[7, 8],
                       [9, 10]])
MATRIX.ndim
```

```text title="Output"
2
```

Indexing pada sumbu ke-0 (PyTorch dimulai dari indeks 0):

```python
MATRIX[0]
```

```text title="Output"
tensor([7, 8])
```

```python
MATRIX[1]
```

```text title="Output"
tensor([ 9, 10])
```

```python
MATRIX.shape
```

```text title="Output"
torch.Size([2, 2])
```

Bentuknya 2 x 2, jadi total ada 4 elemen.

## Tensor

Sekarang tiga pasang kurung siku:

```python
TENSOR = torch.tensor([[[1, 2, 3],
                        [3, 6, 9],
                        [2, 5, 4]]])
TENSOR.ndim
```

```text title="Output"
3
```

```python
TENSOR.shape
```

```text title="Output"
torch.Size([1, 3, 3])
```

Artinya ada **satu** tensor berukuran **3 x 3**:

- Kurung siku terluar sesuai dengan angka `1` (dimensi ke-0).
- Kurung siku di tengah sesuai dengan angka `3` pertama (dimensi ke-1), yaitu tiga baris.
- Kurung siku terdalam sesuai dengan angka `3` kedua (dimensi ke-2), yaitu tiga elemen per baris.

```python
TENSOR[0]
```

```text title="Output"
tensor([[1, 2, 3],
        [3, 6, 9],
        [2, 5, 4]])
```

Pada praktiknya kita jarang membuat tensor dengan tangan. PyTorch akan membuatnya di balik layar.
Namun penting untuk memahami bahwa semua ini adalah blok bangunan dasar model dan neural network
yang akan kita bangun.

## Catatan Colab

- Colab memberi peringatan jika kamu memakai GPU tapi tidak memanfaatkannya. GPU tidak gratis bagi
  penyedia layanan, jadi jika tidak dipakai, ubah *hardware accelerator* ke **None** agar orang lain bisa memakainya.
  Kamu bisa mengubahnya kembali kapan saja.
- Jika instance Colab restart (misalnya setelah beberapa jam, dan lamanya tidak pasti), kamu perlu menjalankan
  ulang cell-cell sebelumnya dengan **Shift + Enter**.

## Latihan

Buat tensor sendiri dengan jumlah kurung siku sesuka kamu, dengan kombinasi angka apa pun.
Lalu coba `ndim`, `shape`, dan indexing seperti di atas.

## Ringkasan

- `torch.tensor(...)` membuat tensor. Scalar punya 0 dimensi, vector 1, matrix 2, dan tensor biasanya 3 atau lebih.
- `ndim` = jumlah pasang kurung siku, `shape` = ukuran tiap dimensi.
- `.item()` mengambil scalar sebagai angka Python. Indexing dimulai dari 0.
