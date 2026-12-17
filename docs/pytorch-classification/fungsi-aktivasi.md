# Fungsi Aktivasi

## Learning objectives

- Meniru fungsi ReLU dan sigmoid dengan operasi tensor.
- Memahami bahwa jaringan saraf adalah tumpukan fungsi linear dan non-linear.
- Memahami mengapa memakai layer bawaan PyTorch lebih baik.

Jaringan saraf tidak diberi tahu pola apa yang harus dipelajari. Ia diberi **alat** (fungsi linear dan non-linear) lalu
mencari sendiri pola terbaik. Jaringan kita hanya empat sampai lima layer, tetapi prinsipnya sama untuk jaringan yang jauh
lebih besar. Mari kita tiru fungsi aktivasinya dari nol.

![ReLU dan sigmoid](../assets/images/activation-functions.svg)

## Tensor contoh

```python
A = torch.arange(-10, 10, 1, dtype=torch.float32)
A.dtype
```

```text title="Output"
torch.float32
```

Tanpa `dtype`, `torch.arange` dengan langkah bilangan bulat menghasilkan `torch.int64`. Kita pakai `float32` agar fungsi
yang dibuat tidak error. Plot `A` adalah **garis lurus** (linear):

```python
plt.plot(A);
```

![Grafik hasil plot](../assets/images/output-fungsi-aktivasi-1.png)

## ReLU

`nn.ReLU` mengembalikan `max(0, x)`. Tiruannya:

```python
def relu(x: torch.Tensor) -> torch.Tensor:
    return torch.maximum(torch.tensor(0), x)  # input harus berupa tensor

plt.plot(relu(A));
```

![Grafik hasil plot](../assets/images/output-fungsi-aktivasi-2.png)

Hasil plotnya sama dengan `torch.relu(A)`: semua nilai negatif menjadi nol, nilai positif tetap.

## Sigmoid

Rumus sigmoid: `1 / (1 + exp(-x))`.

```python
def sigmoid(x):
    return 1 / (1 + torch.exp(-x))

plt.plot(torch.sigmoid(A))  # versi PyTorch
plt.plot(sigmoid(A));       # versi kita
```

![Grafik hasil plot](../assets/images/output-fungsi-aktivasi-3.png)

Dua kurva itu berimpit: kita berhasil meniru `torch.sigmoid`.

## Kesimpulan

Dengan ini kita sudah meniru layer linear dan ReLU, jadi sebenarnya model kita bisa dibangun dari nol. Tetapi memakai
layer PyTorch jauh lebih mudah. Kita menyusun jaringan seperti **bata Lego**. Layer bawaan sudah diuji
terhadap error, dihitung secepat mungkin di balik layar, dan memanfaatkan GPU.

Yang dilakukan model saat belajar: menyesuaikan nilai-nilai parameter untuk menurunkan loss dan menaikkan akurasi, dengan
menggabungkan layer linear dan fungsi non-linear. Prinsip ini sama pada dataset kecil maupun model sangat besar.

Berikutnya: masalah **multiclass**.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan.

```python
import torch

import matplotlib.pyplot as plt

A = torch.arange(-10, 10, 1, dtype=torch.float32)
A.dtype

plt.plot(A);
plt.show()

def relu(x: torch.Tensor) -> torch.Tensor:
    return torch.maximum(torch.tensor(0), x)  # input harus berupa tensor

plt.plot(relu(A));
plt.show()

def sigmoid(x):
    return 1 / (1 + torch.exp(-x))

plt.plot(torch.sigmoid(A))  # versi PyTorch
plt.plot(sigmoid(A));       # versi kita
plt.show()
```

## Ringkasan

- ReLU = `max(0, x)`, sigmoid = `1 / (1 + exp(-x))`; keduanya mudah ditiru dengan operasi tensor.
- Jaringan saraf adalah tumpukan fungsi linear dan non-linear.
- Layer bawaan PyTorch lebih cepat, teruji, dan mendukung GPU.
