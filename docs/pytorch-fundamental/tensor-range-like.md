# Tensor Range dan Like

## Learning objectives

- Membuat deretan angka dengan `torch.arange`.
- Membuat tensor dengan bentuk yang sama dengan tensor lain memakai fungsi `*_like`.

## Range dengan `torch.arange`

`torch.range` sudah **deprecated** (dengan PyTorch 1.10 muncul pesan bahwa fungsi ini akan dihapus pada rilis
mendatang). Jika menemukan kode lama yang memakainya, gantilah dengan `torch.arange`.

```python
import torch

torch.arange(0, 10)
```

```text title="Output"
tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
```

Angka akhir tidak ikut dihitung (berhenti di `end - 1`). Untuk 1 sampai 10:

```python
one_to_ten = torch.arange(start=1, end=11, step=1)
one_to_ten
```

```text title="Output"
tensor([ 1,  2,  3,  4,  5,  6,  7,  8,  9, 10])
```

Parameternya: `start`, `end`, dan `step` (langkah, bawaannya 1). Contoh dengan langkah 77:

```python
torch.arange(start=0, end=1000, step=77)
```

```text title="Output"
tensor([  0,  77, 154, 231, 308, 385, 462, 539, 616, 693, 770, 847, 924])
```

Dokumentasinya ada di situs PyTorch (`torch.arange`). Di Colab, `Shift + Tab` kadang bisa menampilkan
docstring, tetapi tidak selalu berhasil.

## Tensor "like"

Misalkan kita punya sebuah tensor dan ingin membuat tensor lain dengan bentuk yang sama,
tanpa menuliskan bentuknya secara eksplisit. Gunakan fungsi yang berakhiran `_like`, misalnya `torch.zeros_like`:

```python
ten_zeros = torch.zeros_like(input=one_to_ten)
ten_zeros
```

```text title="Output"
tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
```

Hasilnya adalah tensor berisi nol dengan bentuk yang sama seperti `one_to_ten`. Pola yang sama berlaku untuk
metode lain yang punya versi `_like`: beri tensor lain sebagai input, dan PyTorch membuat tensor serupa
dengan bentuk yang sama.

## Troubleshooting di Colab

- Jika sel berjalan terlalu lama, klik tombol untuk menghentikannya.
- Jika ada error aneh, coba **Runtime > Restart runtime** atau **Restart and run all**. Ini memulai ulang
  mesin di balik notebook lalu menjalankan semua cell sampai posisi sekarang.
- Tidak ada cara baku untuk mengatasi error: banyak yang sifatnya coba-dan-periksa.

## Latihan

Buat deretan angka dengan `torch.arange`, lalu buat tensor nol dengan bentuk yang sama memakai `zeros_like`.

## Ringkasan

- Pakai `torch.arange(start, end, step)`, bukan `torch.range` yang sudah deprecated.
- Fungsi `*_like` (misalnya `torch.zeros_like`) membuat tensor dengan bentuk yang sama seperti tensor input.
