# Prediksi pada Seluruh Data Uji

## Learning objectives

- Membuat prediksi pada seluruh data uji.
- Menyiapkan `torchmetrics` dan `mlxtend` untuk confusion matrix.
- Mengecek versi pustaka dan memasangnya jika perlu.

Cara lain untuk mengevaluasi model klasifikasi adalah **confusion matrix**, yaitu cara yang bagus untuk mengevaluasi model klasifikasi secara visual.
Akurasi adalah metrik standar, dan ada juga *precision*, *recall*, *F1-score*, dan confusion matrix.

Langkahnya:

1. Buat prediksi dengan model terlatih pada **seluruh** data uji (sebelumnya hanya sembilan sampel).
2. Buat confusion matrix dengan `torchmetrics.ConfusionMatrix`.
3. Plot confusion matrix dengan `mlxtend.plotting.plot_confusion_matrix`.

`torchmetrics` adalah paket berisi banyak metrik evaluasi (sekitar 25 metrik klasifikasi) yang dibuat dengan gaya PyTorch. `mlxtend`
adalah pustaka bantu yang menyediakan fungsi yang sering dibutuhkan, seperti memplot confusion matrix (dibuat oleh Sebastian Raschka).

## Langkah 1: prediksi pada seluruh data uji

```python
from tqdm.auto import tqdm

# 1. Buat prediksi dengan model terlatih
y_preds = []
model_2.eval()
with torch.inference_mode():
    for X, y in tqdm(test_dataloader, desc="Making predictions..."):
        # Kirim data dan target ke device
        X, y = X.to(device), y.to(device)

        # Forward pass
        y_logit = model_2(X)

        # Logit -> probabilitas -> label
        y_pred = torch.softmax(y_logit.squeeze(), dim=0).argmax(dim=1)

        # Pindahkan ke CPU untuk evaluasi
        y_preds.append(y_pred.cpu())

# Gabungkan list tensor menjadi satu tensor
y_pred_tensor = torch.cat(y_preds)
len(y_pred_tensor)
```

```text title="Output"
10000
```

- Isi loopnya seperti testing loop, tetapi tanpa loss dan hasilnya ditambahkan ke list.
- Mengubah logit menjadi probabilitas dengan softmax tidak wajib: kamu bisa melangkahi softmax dan langsung `argmax` pada logit. Di sini
  kita lakukan untuk kelengkapan.
- Hati-hati dengan dimensi pada softmax dan `argmax`. Dimensi yang berbeda memberi hasil berbeda, jadi cek input dan outputnya.
- Hasil dipindahkan ke CPU karena pustaka plotting menginginkannya di CPU.
- `torch.cat` menggabungkan list tensor menjadi satu tensor. Panjangnya **10.000**, satu prediksi per sampel uji (313 batch dengan ukuran 32;
  progress bar menampilkan 313 langkah).

## Memasang pustaka

`torchmetrics` tidak tersedia secara bawaan di Google Colab (saat materi ini ditulis), dan `mlxtend` yang ada di Colab versinya terlalu lama. Fungsi
`plot_confusion_matrix` membutuhkan **`mlxtend` versi 0.19.0 atau lebih baru**. Jika kamu menjalankannya di mesin lokal, pustaka ini mungkin sudah ada.
Maka kita coba impor, dan pasang jika belum:

```python
# Pasang torchmetrics dan mlxtend jika belum ada atau versinya terlalu rendah
try:
    import torchmetrics, mlxtend
    print(f"mlxtend version: {mlxtend.__version__}")
    assert int(mlxtend.__version__.split(".")[1]) >= 19, "mlxtend verison should be 0.19.0 or higher"
except:
    !pip install -q torchmetrics -U mlxtend  # -U untuk memperbarui mlxtend
    import torchmetrics, mlxtend
    print(f"mlxtend version: {mlxtend.__version__}")
```

- Blok `try` mengimpor kedua pustaka dan memastikan versi `mlxtend` minimal 0.19. Jika salah satu gagal, blok `except` memasangnya dengan `pip`
  (tanda `-U` memperbarui `mlxtend`).
- Setelah pemasangan, di Colab kamu mungkin perlu **me-restart runtime** agar versi baru terbaca, lalu menjalankan ulang seluruh sel
  (**Run all**). Jika ada error pada sel yang tidak terkait (misalnya error device yang sama seperti sebelumnya), lanjutkan dengan **Run after**
  pada sel berikutnya. Seluruh model akan dilatih ulang.
- Setelah impor ulang, pastikan `mlxtend` versi 0.19.0 atau lebih tinggi.

Kini kita punya 10.000 prediksi dan pustakanya sudah siap.

## Ringkasan

- Confusion matrix adalah cara visual yang kuat untuk mengevaluasi model klasifikasi.
- Buat prediksi pada seluruh data uji, kumpulkan dalam list, lalu `torch.cat` menjadi satu tensor (10.000 elemen).
- Pasang `torchmetrics` dan `mlxtend` (versi 0.19.0 atau lebih tinggi) bila belum tersedia.
