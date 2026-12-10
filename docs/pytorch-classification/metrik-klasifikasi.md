# Metrik Klasifikasi

## Learning objectives

- Mengenal metrik evaluasi klasifikasi selain akurasi.
- Mengetahui kapan akurasi kurang cocok dipakai.
- Memakai `torchmetrics` dan memahami syarat device-nya.

Mengevaluasi model sama pentingnya dengan melatihnya. Sejauh ini kita memakai **akurasi**, yaitu dari 100 sampel
berapa yang ditebak benar. Akurasi uji model multiclass kita hampir 100%, hanya beberapa titik sulit yang meleset.
Berikut metrik lain yang umum dipakai.

## Ikhtisar metrik

| Metrik | Keterangan | Kode |
| --- | --- | --- |
| **Akurasi** | Metrik bawaan untuk masalah klasifikasi. Kurang cocok untuk kelas yang tidak seimbang | `torchmetrics.Accuracy()` atau `sklearn.metrics.accuracy_score()` |
| **Precision** | Makin tinggi, makin sedikit *false positive* | `torchmetrics.Precision()` atau `sklearn.metrics.precision_score()` |
| **Recall** | Makin tinggi, makin sedikit *false negative* | `torchmetrics.Recall()` atau `sklearn.metrics.recall_score()` |
| **F1-score** | Menggabungkan precision dan recall, jalan tengah antara keduanya | `torchmetrics.F1Score()` atau `sklearn.metrics.f1_score()` |
| **Confusion matrix** | Tabel prediksi benar dan salah per kelas | `torchmetrics.ConfusionMatrix` atau `sklearn.metrics.plot_confusion_matrix()` |
| **Classification report** | Mengumpulkan beberapa metrik sekaligus | `sklearn.metrics.classification_report()` |

Istilah di rumusnya:

- **TP** (*true positive*): prediksi positif yang benar.
- **TN** (*true negative*): prediksi negatif yang benar.
- **FP** (*false positive*): prediksi positif yang salah.
- **FN** (*false negative*): prediksi negatif yang salah.

Rumusnya: `akurasi = (TP + TN) / (TP + TN + FP + FN)`, `precision = TP / (TP + FP)`, dan
`recall = TP / (TP + FN)`.

## Kapan memakai yang mana

- **Akurasi** cocok untuk kelas yang **seimbang**. Contoh yang kurang cocok: 1000 sampel kelas 1 tetapi hanya 10 sampel
  kelas 0 (tidak seimbang). Untuk kasus begini, pertimbangkan precision dan recall.
- Jika *false positive* tidak diinginkan, naikkan **precision**. Jika *false negative* tidak diinginkan, naikkan **recall**.
- Ada **precision-recall trade-off**: umumnya menaikkan precision menurunkan recall, dan sebaliknya. Kamu akan merasakannya
  lewat eksperimen mengevaluasi model.
- **F1-score** menggabungkan keduanya jika kamu ingin sesuatu di antaranya.

Untuk bacaan tambahan tentang kapan memakai precision dan recall, cari artikel *Beyond Accuracy: Precision and Recall*.

## Memakai `torchmetrics`

Scikit-Learn punya banyak implementasi metrik klasifikasi. `torchmetrics` adalah pustaka bergaya PyTorch. Kita sudah
menulis fungsi akurasi sendiri, tetapi `torchmetrics` menyediakan metrik siap pakai yang bekerja dengan tensor. Jika belum
terpasang di notebook, pasang dulu:

```python
!pip install torchmetrics
```

Lalu:

```python
from torchmetrics import Accuracy

# Siapkan metrik (versi terbaru meminta task dan jumlah kelas)
torchmetric_accuracy = Accuracy(task="multiclass", num_classes=4).to(device)

# Hitung akurasi model multiclass kita
torchmetric_accuracy(y_preds, y_blob_test)
```

Hasilnya sekitar 99,5% pada percobaan di sini, sejalan dengan fungsi akurasi buatan kita. Nilai di lingkunganmu bisa berbeda
sedikit.

!!! warning "Metrik harus satu device dengan data"
    Karena `torchmetrics` bergaya PyTorch, objek metriknya juga punya device. Awalnya ia berada di CPU. Jika data di GPU,
    muncul error `Expected all tensors to be on the same device`. Pindahkan dengan `.to(device)`, seperti pada kode di atas.

Jelajahi modul `torchmetrics` untuk melihat ragam metrik klasifikasinya. Jika ingin membuat metrik sendiri, kamu bisa
membuat subclass dari class `Metric`.

## Ringkasan

- Akurasi baik untuk kelas seimbang. Untuk kelas tidak seimbang, lihat precision, recall, dan F1-score.
- Precision menekan *false positive*, recall menekan *false negative*, dan keduanya saling tarik-menarik.
- `torchmetrics` dan Scikit-Learn menyediakan banyak metrik klasifikasi siap pakai.
- Objek metrik `torchmetrics` harus berada di device yang sama dengan datanya.
