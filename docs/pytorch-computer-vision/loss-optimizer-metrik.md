# Loss, Optimizer, dan Metrik

## Learning objectives

- Memilih loss function, optimizer, dan metrik evaluasi untuk klasifikasi multiclass.
- Mengunduh `helper_functions.py` dan mengimpor fungsi akurasi.
- Memahami praktik memisahkan fungsi bantu ke file `.py`.

Kita sudah punya data dalam bentuk tensor dan model baseline. Langkah berikutnya di alur kerja: memilih loss function dan
optimizer.

## Pilihan

| Komponen | Pilihan | Alasan |
| --- | --- | --- |
| Loss function | `nn.CrossEntropyLoss()` | Data multiclass |
| Optimizer | `torch.optim.SGD` (*stochastic gradient descent*) | Optimizer tingkat dasar. Adam juga pilihan |
| Metrik evaluasi | **Akurasi** | Masalah klasifikasi |

Untuk akurasi, kita bisa memakai `torchmetrics` atau fungsi `accuracy_fn` yang sudah kita tulis di bab klasifikasi. Fungsi
itu juga sudah disimpan di `helper_functions.py`.

## Mengunduh `helper_functions.py`

Praktik yang umum pada proyek Python besar, terutama deep learning, adalah memisahkan fungsionalitas ke beberapa file Python
agar kode yang sama tidak ditulis ulang. Misalnya training dan testing loop yang sudah berhasil bisa disimpan ke file `.py` lalu
diimpor.

```python
import requests
from pathlib import Path

# Unduh helper functions jika belum ada
if Path("helper_functions.py").is_file():
    print("helper_functions.py already exists, skipping download...")
else:
    print("Downloading helper_functions.py")
    request = requests.get("https://raw.githubusercontent.com/mrdbourke/pytorch-deep-learning/main/helper_functions.py")
    with open("helper_functions.py", "wb") as f:
        f.write(request.content)
```

Penting: yang diunduh adalah URL **raw** dari file di GitHub. Di kode ini, Python membuat file `helper_functions.py` dengan
izin tulis biner, lalu menulis isi hasil unduhan ke dalamnya.

```python
# Impor fungsi akurasi
from helper_functions import accuracy_fn
```

Editor mungkin menampilkan peringatan bahwa impor tidak ditemukan, tetapi kodenya tetap berjalan. Isi `helper_functions.py`
bisa kamu sesuaikan dengan fungsi bantu yang kamu perlukan. (`accuracy_fn` punya *docstring* yang menjelaskan bahwa fungsi itu
menghitung akurasi antara label asli dan prediksi.)

## Membuat loss function dan optimizer

```python
# Loss function untuk multiclass
loss_fn = nn.CrossEntropyLoss()

# Optimizer: perbarui parameter model_0
optimizer = torch.optim.SGD(params=model_0.parameters(),
                            lr=0.1)
```

Parameter yang dioptimalkan adalah semua angka acak di `model_0`, agar lebih baik mewakili data. Learning rate 0,1 sengaja
tinggi karena dataset ini sederhana. Jika tidak berhasil, kita bisa menyesuaikannya lewat eksperimen.

## Ringkasan

- Loss: `nn.CrossEntropyLoss`. Optimizer: `torch.optim.SGD` (`lr=0.1`). Metrik: akurasi.
- `helper_functions.py` diunduh dari URL raw GitHub, lalu `accuracy_fn` diimpor.
- Memisahkan fungsi bantu ke file `.py` membuat kode tidak perlu ditulis ulang.
