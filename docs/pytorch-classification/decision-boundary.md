# Decision Boundary

## Learning objectives

- Membaca hasil training yang tidak membaik dan mendiagnosisnya.
- Mengunduh dan memakai `helper_functions.py` untuk menampilkan decision boundary.
- Memahami mengapa model dengan layer linear tidak bisa memisahkan data melingkar.

Jalankan training loop dari sub-bab sebelumnya selama 100 epoch. Training berjalan cepat karena GPU dan datanya kecil.
Jaringan lain tidak selalu secepat ini.

## Hasil yang janggal

Hasilnya aneh:

- Loss hanya sekitar 0.69 dan hampir tidak turun.
- Akurasi sekitar 50%, bahkan bisa turun dari nilai awal.

Nilai ideal: akurasi 100% dan loss 0. Model sepertinya tidak belajar apa pun.

Periksa jumlah tiap kelas:

```python
circles.label.value_counts()
```

```text title="Output"
label
1    500
0    500
Name: count, dtype: int64
```

Ada 500 sampel kelas 1 dan 500 sampel kelas 0, jadi dataset **seimbang**. Pada data training, 400 per kelas, dan pada data
uji 100 per kelas. Dengan data seimbang dan hanya dua kelas, model yang akurasinya sekitar 50% sama dengan melempar koin:
**tebakan acak**.

Kode training-nya benar karena pola yang sama sudah terbukti bisa melatih model. Jadi masalahnya ada pada model atau
datanya. Kita selidiki dengan **memvisualisasikan prediksi**. Motto penjelajah data: *visualize, visualize, visualize*.

## Mengunduh `helper_functions.py`

Ada fungsi `plot_decision_boundary` yang disiapkan lebih dulu (terinspirasi dari materi *Made With ML*). Fungsi ini
berada di file `helper_functions.py` pada repositori GitHub materi. Daripada menyalin kodenya, kita unduh lewat kode.
Modul `requests` di Python dipakai untuk meminta isi sebuah URL:

```python
import requests
from pathlib import Path

# Unduh helper functions jika belum ada
if Path("helper_functions.py").is_file():
    print("helper_functions.py already exists, skipping download")
else:
    print("Downloading helper_functions.py")
    request = requests.get("https://raw.githubusercontent.com/mrdbourke/pytorch-deep-learning/main/helper_functions.py")
    with open("helper_functions.py", "wb") as f:
        f.write(request.content)

from helper_functions import plot_predictions, plot_decision_boundary
```

```text title="Output"
helper_functions.py already exists, skipping download
```

- `Path(...).is_file()` memeriksa apakah file sudah ada agar tidak diunduh ulang.
- URL harus berupa versi **raw** dari file di GitHub.
- `open(..., "wb")` membuka file untuk ditulis (*write binary*) dan `f.write(request.content)` menuliskan isinya.

Isi file ini hanya kode Python biasa. Di dalamnya, fungsi membuat prediksi dengan model PyTorch dan menangani kasus
biner maupun multiclass. Kamu bisa membacanya langkah demi langkah. Fungsi `plot_predictions` dari bab sebelumnya juga
ada di sana.

## Apa itu decision boundary?

**Decision boundary** (batas keputusan) adalah garis atau kurva yang dipakai model untuk **memisahkan satu kelas dari
kelas lain**. Titik di satu sisi batas ditebak sebagai label 1, dan titik di sisi lain sebagai label 0.

Batas itu berasal dari cara model menebak. Untuk tiap titik (`X1`, `X2`), model menghasilkan logit, lalu logit diubah
menjadi label:

```python
prob = torch.sigmoid(logit)   # probabilitas, 0 sampai 1
label = torch.round(prob)     # label, 0 atau 1
```

Decision boundary berada di kumpulan titik yang probabilitasnya tepat `0.5`, atau logitnya `0`. Di situ model sama
ragunya terhadap kedua kelas.

Untuk menggambarnya, `plot_decision_boundary` bekerja kira-kira seperti ini:

1. Membuat banyak titik rapat yang memenuhi seluruh bidang plot.
2. Meminta model menebak label setiap titik tersebut.
3. Mewarnai bidang sesuai tebakan itu.
4. Menaruh data asli di atasnya.

Pertemuan dua warna itulah decision boundary. Titik data yang berada di warna yang sesuai berarti ditebak benar,
sedangkan yang berada di warna yang salah berarti ditebak keliru.

## Menampilkan decision boundary

```python
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.title("Train")
plot_decision_boundary(model_0, X_train, y_train)
plt.subplot(1, 2, 2)
plt.title("Test")
plot_decision_boundary(model_0, X_test, y_test)
```

![Decision boundary model_0 berupa garis lurus](../assets/images/output-decision-boundary-2.png)

`plt.subplot(1, 2, 1)` berarti 1 baris, 2 kolom, dan plot ini menempati kotak pertama. Plot berikutnya masuk ke
kotak kedua. Docstring fungsi menunjukkan masukannya: model (`nn.Module`), `X`, dan `y` (tensor).

Hasilnya: model hanya menarik **garis lurus** di antara data. Padahal data kita berbentuk lingkaran. Pantas akurasinya
sekitar 50%: garis lurus hanya membelah data menjadi dua bagian yang sama-sama campuran merah dan biru.

## Mengapa garis lurus?

![Perbandingan decision boundary: garis lurus model linear membelah dua lingkaran sehingga tiap sisi berisi campuran kelas, sedangkan batas melengkung memisahkan lingkaran dalam dari lingkaran luar](../assets/images/decision-boundary.svg)

Lihat kembali model kita. Isinya hanya dua layer `nn.Linear`. Garis **linear** adalah garis lurus. Pertanyaan renungan:
bisakah data melingkar dipisahkan dengan garis lurus saja? Mungkin saja jika kita menggambar banyak garis lurus lalu
melengkungkannya, tetapi ada cara yang lebih mudah, yang dibahas nanti.

## Tantangan

Coba latih model selama 1000 epoch. Apakah hasilnya membaik? Jika tidak, pikirkan mengapa. Beberapa sub-bab berikutnya
mencoba memperbaiki model.

## Kode lengkap

Semua kode yang dibutuhkan halaman ini, berurutan dan bisa langsung dijalankan. `torch.manual_seed(42)` ditambahkan
sebelum model dibuat agar hasilnya bisa diulang.

```python
from sklearn.datasets import make_circles

# Buat 1000 sampel
n_samples = 1000

X, y = make_circles(n_samples,
                    noise=0.03,
                    random_state=42)

len(X), len(y)

import matplotlib.pyplot as plt

import pandas as pd

circles = pd.DataFrame({"X1": X[:, 0],
                        "X2": X[:, 1],
                        "label": y})
circles.head(10)

import torch

X = torch.from_numpy(X).type(torch.float)
y = torch.from_numpy(y).type(torch.float)

X[:5], y[:5]

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X,
                                                    y,
                                                    test_size=0.2,
                                                    random_state=42)

len(X_train), len(X_test), len(y_train), len(y_test)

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

# Loss function
loss_fn = nn.BCEWithLogitsLoss()  # sudah ada sigmoid di dalamnya

# Optimizer
optimizer = torch.optim.SGD(params=model_0.parameters(),
                            lr=0.1)

def accuracy_fn(y_true, y_pred):
    correct = torch.eq(y_true, y_pred).sum().item()
    acc = (correct / len(y_pred)) * 100
    return acc

torch.manual_seed(42)
torch.cuda.manual_seed(42)

epochs = 100

# Pindahkan data ke device target
X_train, y_train = X_train.to(device), y_train.to(device)
X_test, y_test = X_test.to(device), y_test.to(device)

for epoch in range(epochs):
    ### Training
    model_0.train()

    # 1. Forward pass: logit -> probabilitas -> label
    y_logits = model_0(X_train).squeeze()
    y_pred = torch.round(torch.sigmoid(y_logits))

    # 2. Hitung loss dan akurasi
    loss = loss_fn(y_logits, y_train)   # BCEWithLogitsLoss meminta logit
    acc = accuracy_fn(y_true=y_train,
                      y_pred=y_pred)

    # 3. Nolkan gradien optimizer
    optimizer.zero_grad()

    # 4. Backpropagation
    loss.backward()

    # 5. Langkah optimizer (gradient descent)
    optimizer.step()

    ### Testing
    model_0.eval()
    with torch.inference_mode():
        # 1. Forward pass
        test_logits = model_0(X_test).squeeze()
        test_pred = torch.round(torch.sigmoid(test_logits))

        # 2. Hitung test loss dan akurasi
        test_loss = loss_fn(test_logits, y_test)
        test_acc = accuracy_fn(y_true=y_test,
                               y_pred=test_pred)

    # Cetak setiap 10 epoch
    if epoch % 10 == 0:
        print(f"Epoch: {epoch} | Loss: {loss:.5f}, Acc: {acc:.2f}% | Test loss: {test_loss:.5f}, Test acc: {test_acc:.2f}%")

circles.label.value_counts()

import requests
from pathlib import Path

# Unduh helper functions jika belum ada
if Path("helper_functions.py").is_file():
    print("helper_functions.py already exists, skipping download")
else:
    print("Downloading helper_functions.py")
    request = requests.get("https://raw.githubusercontent.com/mrdbourke/pytorch-deep-learning/main/helper_functions.py")
    with open("helper_functions.py", "wb") as f:
        f.write(request.content)

from helper_functions import plot_predictions, plot_decision_boundary

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.title("Train")
plot_decision_boundary(model_0, X_train, y_train)
plt.subplot(1, 2, 2)
plt.title("Test")
plot_decision_boundary(model_0, X_test, y_test)
plt.show()
```

## Ringkasan

- Loss sekitar 0.69 dan akurasi sekitar 50% pada data seimbang sama dengan tebakan acak.
- Visualisasi decision boundary membantu mendiagnosis masalah. `plot_decision_boundary` ada di `helper_functions.py`.
- Model yang hanya berisi layer linear hanya mampu menarik garis lurus, sehingga tidak cukup untuk data melingkar.
