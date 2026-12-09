# Reproducibility

## Learning objectives

- Memahami kenapa angka acak perlu dibuat bisa diulang.
- Memakai `torch.manual_seed` untuk "memberi rasa" pada keacakan.

Neural network belajar dengan cara: mulai dari angka acak, jalankan operasi tensor, perbarui angka acak itu
agar menjadi representasi data yang lebih baik, lalu ulangi lagi dan lagi.

Namun untuk eksperimen yang bisa **direproduksi**, kadang kita tidak ingin terlalu banyak keacakan.
Misalnya kamu membagikan notebook ke teman dan ingin mereka melihat hasil yang sama.

## Keacakan semu (pseudorandom)

Komputer pada dasarnya bersifat deterministik: menjalankan langkah yang sama berulang-ulang. Maka keacakan
yang kita pakai disebut *pseudorandom* (acak semu). **Random seed** "memberi rasa" pada keacakan itu
(*flavour the randomness*), sehingga hasilnya bisa direproduksi.

## Tanpa seed

```python
import torch

random_tensor_A = torch.rand(3, 4)
random_tensor_B = torch.rand(3, 4)

print(random_tensor_A)
print(random_tensor_B)
print(random_tensor_A == random_tensor_B)
```

Setiap dijalankan, angkanya berbeda (maka isinya tidak dicantumkan di sini). Operator `==` membandingkan
dua tensor elemen demi elemen. Peluang ada yang sama sangat kecil, jadi hampir semuanya `False`.

## Dengan seed

```python
RANDOM_SEED = 42

torch.manual_seed(RANDOM_SEED)
random_tensor_C = torch.rand(3, 4)

torch.manual_seed(RANDOM_SEED)
random_tensor_D = torch.rand(3, 4)

print(random_tensor_C == random_tensor_D)
```

```text title="Output"
tensor([[True, True, True, True],
        [True, True, True, True],
        [True, True, True, True]])
```

Angka seed bisa apa saja: 42, 0, 1234, dan seterusnya. Masing-masing seperti "rasa" keacakan yang berbeda.

!!! warning "Seed harus dipasang setiap kali"
    `torch.manual_seed` umumnya hanya berlaku untuk **satu blok kode**, yaitu pemanggilan acak
    berikutnya. Jika kamu membuat tensor acak satu demi satu, panggil `torch.manual_seed(...)` setiap sebelum
    memanggil `torch.rand`. Jika baris seed kedua dihapus, `random_tensor_D` tidak akan memakai seed,
    sehingga hasilnya tidak sama dengan `random_tensor_C`.

Angkanya tetap terlihat acak, tetapi sekarang reproducible: jika temanmu menjalankan blok kode yang sama, ia
idealnya mendapat keluaran numerik yang sama.

## Sumber bacaan

- Dokumen *PyTorch reproducibility* di situs PyTorch: baru tersentuh permukaannya di sini.
- Halaman Wikipedia tentang *random seed* dan *pseudorandom number generator*. Konsep seed berlaku
  universal, termasuk di NumPy.

## Ringkasan

- Seed membuat keacakan semu bisa diulang.
- Pakai `torch.manual_seed(seed)` tepat sebelum setiap pemanggilan acak yang ingin direproduksi.
