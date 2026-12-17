# nn.Sequential

## Learning objectives

- Membuat model yang sama dengan `nn.Sequential`.
- Mengetahui kapan memakai `nn.Sequential` dan kapan membuat subclass `nn.Module`.
- Membaca isi `state_dict` untuk melihat parameter yang dibuat PyTorch.

Karena model kita sederhana (hanya dua layer), kita bisa membuatnya dengan lebih ringkas lewat `nn.Sequential`.

!!! info "Tentang output"
    Output di halaman ini berasal dari menjalankan "Kode lengkap" di bagian bawah, memakai GPU dan PyTorch 2.15.
    Angka acak (bobot, logit, loss, akurasi) bisa sedikit berbeda di lingkunganmu.

## Apa itu `nn.Sequential`

`nn.Sequential` adalah wadah (*container*) dari `torch.nn` yang menampung beberapa layer dan menjalankannya **secara
berurutan**. Data masuk ke layer pertama, keluarannya masuk ke layer kedua, dan seterusnya sampai layer terakhir.

Pada `CircleModelV0` sebelumnya, urutan itu kita tulis sendiri di method `forward`:

```python
def forward(self, x):
    return self.layer_2(self.layer_1(x))
```

Dengan `nn.Sequential`, urutan itu cukup ditentukan dari susunan layer saat membuat model. Hal-hal yang perlu diketahui:

- **Tanpa subclass dan tanpa `forward`.** Kita cukup menyebutkan layer-layernya, dan `nn.Sequential` menyiapkan
  komputasi maju sendiri.
- **Urutan penulisan = urutan eksekusi.** Layer yang ditulis pertama dijalankan pertama.
- **Layer diberi indeks.** Layer-layer itu diberi nama `0`, `1`, dan seterusnya sesuai urutannya. Kita akan melihatnya
  di output model dan di `state_dict`.
- **Aturan ukuran tetap berlaku.** `out_features` sebuah layer harus sama dengan `in_features` layer sesudahnya, sama
  seperti pada subclass `nn.Module`.

Konsekuensinya, `nn.Sequential` dipakai untuk model **sederhana**, yaitu data hanya melewati layer satu per satu secara
lurus. Makin rumit komputasi majunya, misalnya ada percabangan atau langkah kustom di `forward`, makin kita perlu membuat
subclass `nn.Module` sendiri. Jadi kerumitan model mengarahkan kita ke subclass, bukan ke `nn.Sequential`. Selengkapnya
dibahas di bagian "Kapan memakai yang mana".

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

```text title="Output"
OrderedDict([('0.weight', tensor([[ 0.5406,  0.5869],
        [-0.1657,  0.6496],
        [-0.1549,  0.1427],
        [-0.3443,  0.4153],
        [ 0.6233, -0.5188]], device='cuda:0')), ('0.bias', tensor([0.6146, 0.1323, 0.5224, 0.0958, 0.3410], device='cuda:0')), ('1.weight', tensor([[-0.0631,  0.3448,  0.0661, -0.2088,  0.1140]], device='cuda:0')), ('1.bias', tensor([-0.2060], device='cuda:0'))])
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

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan. `torch.manual_seed(42)` ditambahkan
sebelum model dibuat agar hasilnya bisa diulang.

```python
import torch
from torch import nn

# Siapkan kode device agnostic
device = "cuda" if torch.cuda.is_available() else "cpu"
device

torch.manual_seed(42)
torch.cuda.manual_seed(42)

model_0 = nn.Sequential(
    nn.Linear(in_features=2, out_features=5),
    nn.Linear(in_features=5, out_features=1)
).to(device)

model_0

class CircleModelV0(nn.Module):
    def __init__(self):
        super().__init__()
        self.two_linear_layers = nn.Sequential(
            nn.Linear(in_features=2, out_features=5),
            nn.Linear(in_features=5, out_features=1)
        )

    def forward(self, x):
        return self.two_linear_layers(x)

model_0.state_dict()
```

## Ringkasan

- `nn.Sequential` membuat model sederhana yang melewati layer secara berurutan, tanpa menulis `forward`.
- Subclass `nn.Module` lebih fleksibel untuk komputasi yang kompleks.
- PyTorch membuat parameter `weight` dan `bias` tiap layer secara otomatis dengan nilai acak.
