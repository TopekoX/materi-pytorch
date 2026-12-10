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

- `Path(...).is_file()` memeriksa apakah file sudah ada agar tidak diunduh ulang.
- URL harus berupa versi **raw** dari file di GitHub.
- `open(..., "wb")` membuka file untuk ditulis (*write binary*) dan `f.write(request.content)` menuliskan isinya.

Isi file ini hanya kode Python biasa. Di dalamnya, fungsi membuat prediksi dengan model PyTorch dan menangani kasus
biner maupun multiclass. Kamu bisa membacanya langkah demi langkah. Fungsi `plot_predictions` dari bab sebelumnya juga
ada di sana.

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

`plt.subplot(1, 2, 1)` berarti 1 baris, 2 kolom, dan plot ini menempati kotak pertama. Plot berikutnya masuk ke
kotak kedua. Docstring fungsi menunjukkan masukannya: model (`nn.Module`), `X`, dan `y` (tensor).

Hasilnya: model hanya menarik **garis lurus** di antara data. Padahal data kita berbentuk lingkaran. Pantas akurasinya
sekitar 50%: garis lurus hanya membelah data menjadi dua bagian yang sama-sama campuran merah dan biru.

## Mengapa garis lurus?

Lihat kembali model kita. Isinya hanya dua layer `nn.Linear`. Garis **linear** adalah garis lurus. Pertanyaan renungan:
bisakah data melingkar dipisahkan dengan garis lurus saja? Mungkin saja jika kita menggambar banyak garis lurus lalu
melengkungkannya, tetapi ada cara yang lebih mudah, yang dibahas nanti.

## Tantangan

Coba latih model selama 1000 epoch. Apakah hasilnya membaik? Jika tidak, pikirkan mengapa. Beberapa sub-bab berikutnya
mencoba memperbaiki model.

## Ringkasan

- Loss sekitar 0.69 dan akurasi sekitar 50% pada data seimbang sama dengan tebakan acak.
- Visualisasi decision boundary membantu mendiagnosis masalah. `plot_decision_boundary` ada di `helper_functions.py`.
- Model yang hanya berisi layer linear hanya mampu menarik garis lurus, sehingga tidak cukup untuk data melingkar.
