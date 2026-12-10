# nn.Sequential

## Learning objectives

- Membuat model yang sama dengan `nn.Sequential`.
- Mengetahui kapan memakai `nn.Sequential` dan kapan membuat subclass `nn.Module`.
- Membaca isi `state_dict` untuk melihat parameter yang dibuat PyTorch.

Karena model kita sederhana (hanya dua layer), kita bisa membuatnya dengan lebih ringkas lewat `nn.Sequential`.

## Kodenya

```python
model_0 = nn.Sequential(
    nn.Linear(in_features=2, out_features=5),
    nn.Linear(in_features=5, out_features=1)
).to(device)

model_0
```

```text title="Output"
Sequential(
  (0): Linear(in_features=2, out_features=5, bias=True)
  (1): Linear(in_features=5, out_features=1, bias=True)
)
```

Ini menimpa `model_0` sebelumnya. Perbedaannya, kelasnya kini `Sequential`, bukan `CircleModelV0`. `nn.Sequential`
mengimplementasikan sebagian besar kode di balik layar. Ia hanya menjalankan data melewati layer pertama, lalu layer
kedua, sesuai urutan, sehingga kita tidak perlu menulis method `forward` sendiri.

## Kapan memakai yang mana

Mengapa tidak langsung memakai ini sejak awal? Karena ketika operasinya lebih kompleks (misalnya jalur komputasi maju
yang lebih rumit), kita perlu membuat subclass `nn.Module` sendiri. Maka penting memahami caranya.

| Cara | Cocok untuk |
| --- | --- |
| `nn.Sequential` | Jaringan sederhana yang hanya melewati layer satu per satu secara berurutan |
| Subclass `nn.Module` | Komputasi maju yang lebih kompleks atau kustom |

Kita bahkan bisa memakai `nn.Sequential` di dalam subclass, misalnya:

```python
class CircleModelV0(nn.Module):
    def __init__(self):
        super().__init__()
        self.two_linear_layers = nn.Sequential(
            nn.Linear(in_features=2, out_features=5),
            nn.Linear(in_features=5, out_features=1)
        )

    def forward(self, x):
        return self.two_linear_layers(x)
```

Hasilnya sama persis. Ini menunjukkan fleksibilitas PyTorch. Ada beberapa cara membuat model: yang paling sederhana
adalah `nn.Sequential`, dan subclass lebih rumit tetapi dapat berkembang untuk jaringan yang jauh lebih kompleks.

## Mengintip isi model

```python
model_0.state_dict()
```

PyTorch membuat tensor `weight` dan `bias` untuk setiap layer sesuai bentuk yang kita tentukan:

| Nama | Bentuk | Penjelasan |
| --- | --- | --- |
| `0.weight` | `[5, 2]` | Layer pertama: lima keluaran, masing-masing dari dua masukan, jadi 10 angka |
| `0.bias` | `[5]` | Satu bias per keluaran layer pertama |
| `1.weight` | `[1, 5]` | Layer kedua: satu keluaran dari lima masukan |
| `1.bias` | `[1]` | Satu bias untuk output |

Awalan `0` dan `1` menunjukkan indeks layer. Bayangkan jika kita harus menulis semua angka itu manual. Padahal ini
baru dua layer dengan hanya 21 angka. Jika diganti menjadi 50 layer dengan 128 fitur per layer, jumlah parameternya melonjak
cepat. Kita biarkan PyTorch yang menanganinya.

Nilai-nilai ini acak (belum diberi seed). Saat training loop nanti dijalankan, optimizer mengubah semuanya sedikit demi
sedikit lewat backpropagation dan gradient descent agar lebih mewakili data.

## Ringkasan

- `nn.Sequential` membuat model sederhana yang melewati layer secara berurutan, tanpa menulis `forward`.
- Subclass `nn.Module` lebih fleksibel untuk komputasi yang kompleks.
- PyTorch membuat parameter `weight` dan `bias` tiap layer secara otomatis dengan nilai acak.
