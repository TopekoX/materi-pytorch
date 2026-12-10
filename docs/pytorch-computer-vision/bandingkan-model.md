# Membandingkan Model

## Learning objectives

- Membandingkan hasil beberapa model dengan `pandas.DataFrame`.
- Menambahkan waktu training ke perbandingan.
- Memahami trade-off antara performa dan kecepatan.

Membandingkan hasil antar eksperimen adalah bagian penting dari eksperimen machine learning. Kita punya tiga dictionary:
`model_0_results`, `model_1_results`, dan `model_2_results`. Karena semuanya memiliki kunci yang sama, kita bisa memasukkannya sebagai list
ke `DataFrame`.

```python
import pandas as pd

compare_results = pd.DataFrame([model_0_results,
                                model_1_results,
                                model_2_results])
compare_results
```

Hasilnya tabel dengan kolom `model_name`, `model_loss`, dan `model_acc`:

- **Model 0** (baseline, dua layer linear): akurasi sekitar 83,4% dan loss sekitar 0,47.
- **Model 1** (dengan non-linearitas, di GPU): lebih buruk daripada baseline.
- **Model 2** (CNN TinyVGG dari CNN Explainer): hasil terbaik sejauh ini.

Masih banyak eksperimen yang bisa dilakukan:

- Memperbesar `hidden_units` TinyVGG, misalnya menjadi 30.
- Menghilangkan layer non-linear jika non-linearitas tidak membantu.
- Mengubah `kernel_size`, `padding`, atau max pool.
- Melatih lebih lama, misalnya 10 epoch.

Silakan coba sendiri.

## Menambahkan waktu training

```python
compare_results["training_time"] = [total_train_time_model_0,
                                    total_train_time_model_1,
                                    total_train_time_model_2]
compare_results
```

Waktu training ikut dilacak karena penting. Kalau sebuah model hanya selisih sekitar 5% akurasi dari CNN, tetapi bisa training dan inference
sepuluh kali lebih cepat, selisih itu mungkin bisa diterima di bidang yang kamu kerjakan. Ini disebut ***performance-speed tradeoff***.

!!! note "Angkamu bisa berbeda"
    Jika angkamu tidak persis sama, tidak masalah. Jika sangat berbeda, periksa apakah seed acak sudah diatur dengan benar (mungkin perlu
    seed CUDA). Waktu training sangat bergantung pada lingkungan komputasi: model 0 dilatih di CPU, dan CPU/GPU yang dialokasikan
    Google Colab bisa berbeda-beda.

## Visualisasi

Apakah tambahan waktu training sekitar 10 detik sepadan dengan peningkatan akurasi sekitar 5%? Untuk masalah "mainan" seperti ini, jawabannya
mungkin tidak penting; pada praktiknya itu bergantung pada masalahnya. Kita buat grafik batang horizontal:

```python
compare_results.set_index("model_name")["model_acc"].plot(kind="barh")
plt.xlabel("accuracy (%)")
plt.ylabel("model");
```

Grafik ini enak dibagikan: jika ada yang bertanya bagaimana eksperimen FashionMNIST-mu, tunjukkan ini. `FashionMNISTModelV2` adalah CNN yang
mereplikasi arsitektur dari CNN Explainer, dilatih di GPU, dan waktu trainingnya ada di tabel.

Angka di atas kertas belum cukup. Tujuan model computer vision adalah memvisualisasikan prediksi, jadi sub-bab berikutnya membuat prediksi
dengan model terbaik.

## Ringkasan

- Kumpulkan hasil tiap eksperimen dalam dictionary yang kuncinya sama, lalu gabungkan dengan `pd.DataFrame`.
- Lacak juga waktu training, bukan hanya akurasi.
- Ada trade-off antara performa dan kecepatan yang perlu dipertimbangkan sesuai masalah.
- CNN adalah model terbaik sejauh ini, tetapi masih banyak eksperimen yang bisa dicoba.
