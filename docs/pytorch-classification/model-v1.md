# Model Lebih Besar

## Learning objectives

- Membuat model dengan hidden unit lebih banyak dan satu layer tambahan.
- Menulis `forward` dengan memanggil layer secara berurutan.
- Memahami mengapa eksperimen yang baik hanya mengubah satu hal.

Kita buat `CircleModelV1`, versi yang ditingkatkan dari `CircleModelV0`. Ini ditulis sebagai subclass `nn.Module`.
Kita bisa memakai `nn.Sequential`, tetapi subclass `nn.Module` dipilih untuk latihan, dan karena akan sering
ditemui pada model yang lebih kompleks.

## Perubahan

1. Hidden unit dari 5 menjadi **10**.
2. Layer dari 2 menjadi **3**.
3. Epoch dari 100 menjadi **1000** (dilakukan saat training).

!!! warning "Satu perubahan per eksperimen"
    Mengubah tiga hal sekaligus punya kelemahan: kalau hasilnya membaik atau memburuk, kita tidak tahu mana
    penyebabnya. Seorang ilmuwan biasanya mengubah satu variabel dalam satu waktu dan mencatat hasilnya. Itu
    disebut *experiment tracking*, dibahas nanti. Di sini ketiganya diubah bersamaan hanya sebagai contoh.

## Kodenya

```python
class CircleModelV1(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_1 = nn.Linear(in_features=2, out_features=10)
        self.layer_2 = nn.Linear(in_features=10, out_features=10)
        self.layer_3 = nn.Linear(in_features=10, out_features=1)

    def forward(self, x):
        # Cara 1: tahap demi tahap
        # z = self.layer_1(x)
        # z = self.layer_2(z)
        # z = self.layer_3(z)
        # return z

        # Cara 2: sekaligus (memanfaatkan optimasi di balik layar)
        return self.layer_3(self.layer_2(self.layer_1(x)))

model_1 = CircleModelV1().to(device)
model_1
```

```text title="Output"
CircleModelV1(
  (layer_1): Linear(in_features=2, out_features=10, bias=True)
  (layer_2): Linear(in_features=10, out_features=10, bias=True)
  (layer_3): Linear(in_features=10, out_features=1, bias=True)
)
```

Penjelasan:

- `layer_1` menerima `in_features=2` karena `X_train` punya dua fitur. `out_features=10` adalah jumlah hidden unit baru.
- `layer_2` menerima 10 (sama dengan keluaran layer sebelumnya) dan mengeluarkan 10.
- `layer_3` menerima 10 dan mengeluarkan **1**, karena `y` hanyalah satu angka. Bentuk input dan output adalah hal
  terpenting di deep learning, dan akan berbeda-beda di materi lain. Pada dataset ini: dua fitur masuk, satu fitur keluar.
- Setiap subclass `nn.Module` harus menimpa `forward`. Variabel antara pada cara 1 boleh diberi nama apa saja. Di sini
  dipakai `z`, huruf yang sering dipakai untuk logit.
- Cara 2 menjalankan semua operasi sekaligus: bagian dalam kurung dihitung dulu (`layer_1`), hasilnya masuk ke
  `layer_2`, lalu ke `layer_3`. Menulisnya begini memungkinkan PyTorch memakai percepatan yang tersedia di balik layar.

Hasil `model_1` adalah model tiga layer dengan hidden unit lebih banyak. Perhatikan `state_dict()`-nya: jumlah angka
yang bisa disesuaikan optimizer jauh lebih banyak dibanding `model_0`.

Selanjutnya: loss function, optimizer, serta training dan evaluation loop untuk `model_1`. Coba kerjakan sendiri
sebelum membaca sub-bab berikutnya.

## Ringkasan

- `CircleModelV1` punya tiga layer `nn.Linear` dengan 10 hidden unit.
- `in_features` dan `out_features` antar layer harus cocok. Layer terakhir memberi satu keluaran.
- Idealnya, ubah satu hyperparameter per eksperimen.
