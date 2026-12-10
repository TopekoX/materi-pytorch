# Membandingkan Kurva Model

## Learning objectives

- Membandingkan hasil beberapa eksperimen secara berdampingan.
- Membuat `DataFrame` dari dictionary hasil dan memplot kurvanya bersama.
- Mengenal alat pelacak eksperimen (TensorBoard, Weights &amp; Biases, MLflow).

Setelah mengevaluasi eksperimen satu per satu, penting membandingkannya satu sama lain. Ada beberapa cara:

1. **Kode manual** (cara yang kita pakai sekarang): fungsi bantu dan plot yang kita tulis sendiri.
2. **Alat pelacak eksperimen.** Alat seperti **TensorBoard** (terintegrasi dengan PyTorch; dibahas di bab selanjutnya), **Weights &amp; Biases**, dan **MLflow** membantu melacak
   eksperimen secara otomatis (misalnya parameter model dan nilai learning rate, ditambah *logging* semua hasil). Materi ini fokus pada PyTorch murni, tetapi kamu akan menemui alat-alat ini
   suatu saat.

Dengan kode manual, hal ini terasa merepotkan. Bayangkan jika ada sepuluh atau bahkan lima model; kita harus menulis banyak kode untuk semua dictionary-nya. Alat tadi melakukannya otomatis. Untuk saat ini kita
lakukan dengan cara paling sederhana.

## DataFrame hasil

Karena hasil model berupa dictionary, kita ubah menjadi `DataFrame`:

```python
import pandas as pd

model_0_df = pd.DataFrame(model_0_results)
model_1_df = pd.DataFrame(model_1_results)
model_0_df
```

Tiap baris adalah satu epoch. Pada `model_0`, loss latih dan loss uji mulai turun, dan akurasi latih dan uji mulai naik. Itu tren yang kita cari. Eksperimen yang bisa dicoba: latih lebih lama untuk melihat apakah membaik.

## Plot perbandingan

Kita ingin memplot hasil `model_0` dan `model_1` pada plot yang sama: satu plot untuk loss latih, loss uji, akurasi latih, dan akurasi uji, masing-masing dengan dua garis (satu per model).
Pola yang sama berlaku walau ada sepuluh eksperimen atau sepuluh metrik.

```python
# Siapkan plot
plt.figure(figsize=(15, 10))

# Jumlah epoch
epochs = range(len(model_0_df))

# Plot loss latih
plt.subplot(2, 2, 1)
plt.plot(epochs, model_0_df["train_loss"], label="Model 0")
plt.plot(epochs, model_1_df["train_loss"], label="Model 1")
plt.title("Train Loss")
plt.xlabel("Epochs")
plt.legend()

# Plot loss uji
plt.subplot(2, 2, 2)
plt.plot(epochs, model_0_df["test_loss"], label="Model 0")
plt.plot(epochs, model_1_df["test_loss"], label="Model 1")
plt.title("Test Loss")
plt.xlabel("Epochs")
plt.legend()

# Plot akurasi latih
plt.subplot(2, 2, 3)
plt.plot(epochs, model_0_df["train_acc"], label="Model 0")
plt.plot(epochs, model_1_df["train_acc"], label="Model 1")
plt.title("Train Accuracy")
plt.xlabel("Epochs")
plt.legend()

# Plot akurasi uji
plt.subplot(2, 2, 4)
plt.plot(epochs, model_0_df["test_acc"], label="Model 0")
plt.plot(epochs, model_1_df["test_acc"], label="Model 1")
plt.title("Test Accuracy")
plt.xlabel("Epochs")
plt.legend();
```

Dua baris dan dua kolom, indeks 1 sampai 4. (Memplot empat grafik sekaligus butuh beberapa detik.) Kamu bisa menjadikannya fungsi untuk memplot sebanyak apa pun hasil model.

## Membaca perbandingan

- **Loss latih.** `model_0` bergerak ke arah yang benar. `model_1` sempat "meledak" (loss naik) pada salah satu epoch lalu mulai turun lagi. Jika pelatihan dilanjutkan, tren loss pada data latih bisa
  saja turun.
- **Loss uji.** `model_1` kemungkinan overfitting pada tahap ini, jadi augmentasi mungkin bukan perubahan terbaik. Perubahan yang bertujuan mencegah overfitting atau underfitting tidak selalu menjamin metrik
  evaluasi bergerak ke arah yang benar. Idealnya loss turun dari kiri atas ke kanan bawah, dan sejauh ini `model_0` unggul.
- **Akurasi latih.** Kedua model bergerak ke arah yang benar (naik dari kiri bawah).
- **Akurasi uji.** `model_1` masih tampak overfitting: hasil pada data latih tidak terbawa ke data uji, padahal data ujilah yang paling penting. Kita ingin model berkinerja baik pada data yang belum pernah dilihat.

Jika grafik memuat banyak eksperimen (lebih dari selusin pada satu masalah itu biasa), garisnya bisa sangat padat. Di situlah TensorBoard, Weights &amp; Biases, dan MLflow berguna.

Setiap rangkaian eksperimen sebaiknya dievaluasi satu per satu **dan** dibandingkan agar kita bisa menengok apa yang berhasil dan apa yang tidak. Jika harus memilih langkah selanjutnya, melatih
keduanya lebih lama dan menambah hidden unit pada tiap layer adalah yang akan dicoba lebih dulu.

Selanjutnya: bagaimana memakai model terlatih untuk memprediksi **gambar kustom milik kita sendiri**.

## Ringkasan

- Bandingkan eksperimen secara berdampingan, bukan hanya satu per satu.
- Ubah dictionary hasil menjadi `DataFrame`, lalu plot metrik tiap model pada grafik yang sama.
- Alat seperti TensorBoard, Weights &amp; Biases, dan MLflow mengotomatiskan pelacakan eksperimen.
- Pada eksperimen ini `model_0` unggul dari `model_1` (dengan augmentasi), yang tampak overfitting.
