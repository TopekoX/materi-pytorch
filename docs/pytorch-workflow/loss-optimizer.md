# Loss dan Optimizer

## Learning objectives

- Memilih loss function untuk masalah regresi dengan `nn.L1Loss`.
- Membuat optimizer `torch.optim.SGD` dan memahami `lr`.
- Membedakan parameter dan hyperparameter.

Melatih model pertama terasa seperti sulap, tetapi lebih seru lagi kalau kodenya kamu tulis sendiri. Tujuannya:
mengecilkan loss function. Optimizer-lah yang menggeser parameter model (`weights` dan `bias`) dari nilai acak
ke nilai yang memperkecil loss.

## Loss function

PyTorch menyediakan banyak loss function di `torch.nn`, sekitar belasan. Mana yang dipakai bergantung pada masalahnya,
dan intuisi itu muncul dari pengalaman. Untuk sekarang:

| Jenis masalah | Contoh loss function |
| --- | --- |
| Regresi (memprediksi angka) | `nn.L1Loss` (mean absolute error), `nn.MSELoss` (mean squared error) |
| Klasifikasi | Cross entropy dan binary cross entropy (dibahas nanti) |

Hati-hati dengan nama. Library machine learning kadang memberi nama berbeda untuk hal yang sama. Di PyTorch,
**`nn.L1Loss` adalah *mean absolute error* (MAE)**, sedangkan `nn.MSELoss` adalah *mean squared error*.

MAE adalah jarak antara prediksi dan nilai sebenarnya (selisih absolut), dirata-ratakan untuk semua sampel.
Jika semua titik merah menimpa titik hijau, MAE bernilai nol, yaitu titik ideal.

![Mean absolute error](../assets/images/mae.svg)

Rumus ini bisa ditulis sendiri dengan `torch.mean(torch.abs(...))`, tetapi versi `torch.nn` yang disarankan:

```python
loss_fn = nn.L1Loss()
loss_fn
```

```text title="Output"
L1Loss()
```

## Optimizer

Optimizer mempertimbangkan loss lalu menggeser parameter model supaya loss turun. Keduanya bekerja
berpasangan, sehingga memilih loss function dan optimizer biasanya satu paket.

Optimizer ada di `torch.optim`. Pilihannya cukup banyak, dan nilai bawaannya umumnya sudah baik. Dua yang
populer: **SGD** (*stochastic gradient descent*) dan **Adam**. Memilih yang terbaik untuk suatu masalah
adalah campuran seni dan sains, dan banyak dicoba-coba. Kita mulai dari SGD.

Gagasan SGD: parameter digeser sedikit secara acak. Jika loss turun, optimizer melanjutkan ke arah itu. Misalnya
menaikkan `weight` menurunkan loss, maka `weight` terus dinaikkan sampai kenaikan berikutnya malah membuat loss naik,
lalu ia berhenti. Hal yang sama berlaku untuk `bias`.

```python
optimizer = torch.optim.SGD(params=model_0.parameters(),
                            lr=0.01)
```

Optimizer memerlukan dua argumen utama:

- **`params`**: parameter model yang dioptimalkan, yaitu `model_0.parameters()`.
- **`lr`** (*learning rate*): besar langkah penyesuaian. Ini mungkin hyperparameter terpenting. Nilai umum
  `0.01` atau `0.001`.

Makin besar learning rate, makin besar perubahan parameter dalam satu langkah. Makin kecil, makin halus perubahannya.

### Parameter vs hyperparameter

- **Parameter**: nilai yang ditetapkan model sendiri (misalnya `weights` dan `bias`).
- **Hyperparameter**: nilai yang kita tetapkan sendiri sebagai data scientist atau machine learning engineer
  (misalnya `lr`).

Di model ini parameter kita buat manual, tetapi di model sungguhan biasanya ditetapkan secara otomatis.

## Loss function dan optimizer mana?

Jawabannya bergantung pada masalah. Untuk **regresi** seperti ini, `nn.L1Loss` dan `torch.optim.SGD`
sudah cukup. Untuk **klasifikasi**, misalnya apakah foto berisi kucing atau anjing, gunakan loss function
klasifikasi biner. Itu dibahas nanti.

Prinsipnya sama, baik model dengan dua parameter maupun jutaan parameter: loss function mengukur seberapa
salah modelnya, dan optimizer menyesuaikan parameter untuk menurunkan loss.

## Ringkasan

- `nn.L1Loss()` adalah mean absolute error untuk regresi.
- `torch.optim.SGD(params, lr)` adalah optimizer. `lr` adalah learning rate.
- Parameter dipelajari model, sedangkan hyperparameter ditetapkan oleh kita.
- Loss function dan optimizer bekerja berpasangan.
