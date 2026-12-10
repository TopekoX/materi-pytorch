# Latihan

## Learning objectives

- Mengulang seluruh alur kerja klasifikasi lewat latihan berbasis kode.
- Mengetahui apa yang sudah dibahas di bab ini.

Latihan berikut seluruhnya berasal dari kode yang ditulis di bab ini, jadi tidak ada hal yang belum dibahas. Tujuannya
melatih kode di sub-bab sebelumnya. Kerjakan sendiri di notebook baru. Jika buntu, lihat kembali catatan dan kode di bab
ini serta dokumentasi PyTorch.

## Latihan

1. **Siapkan lingkungan**: impor `torch` dan buat kode device agnostic.
2. **Buat dataset** dengan `make_circles` dari Scikit-Learn, ubah menjadi `DataFrame`, lalu visualisasikan.
3. **Ubah data menjadi tensor** `float32` dan bagi menjadi data latih dan uji dengan `train_test_split`.
4. **Bangun model klasifikasi** dengan subclass `nn.Module`. Gunakan fungsi aktivasi non-linear (misalnya `nn.ReLU`) di antara layer.
5. **Pilih loss function dan optimizer**, lalu tulis training loop dan testing loop yang menghitung loss dan akurasi.
6. **Evaluasi** dengan memvisualisasikan decision boundary dengan `plot_decision_boundary`.
7. **Ulangi untuk masalah multiclass** dengan `make_blobs`: softmax, `CrossEntropyLoss`, dan label bertipe `torch.long`.

Tantangan tambahan dari bab ini:

- Latih `model_3` agar akurasi data uji melebihi 80%. Tambah layer, tambah hidden unit, latih lebih lama, atau turunkan learning rate.
- Latih `model_0` selama 1000 epoch dan jelaskan mengapa hasilnya tidak membaik.
- Bandingkan model multiclass dengan dan tanpa ReLU.
- Coba precision, recall, dan F1-score dengan `torchmetrics` atau Scikit-Learn.

## Bacaan tambahan

- Dokumentasi `torch.nn`, terutama bagian *non-linear activations* dan loss function.
- Artikel *Beyond Accuracy: Precision and Recall* tentang kapan memakai precision dan recall.
- Modul `torchmetrics`, terutama metrik klasifikasi.
- ML Glossary, Wikipedia, dan Machine Learning Mastery untuk memahami cross entropy loss.
- TensorFlow Playground untuk bereksperimen dengan learning rate dan fungsi aktivasi secara visual.

## Rangkuman bab

Yang sudah dibahas di bab ini:

- Jenis klasifikasi (biner, multiclass, multi-label), bentuk input dan output, serta arsitektur model klasifikasi.
- Membuat data dengan `make_circles`, mengubahnya menjadi tensor, dan membaginya menjadi data latih dan uji.
- Model dengan `nn.Module` dan `nn.Sequential`, serta kode device agnostic.
- Logit, probabilitas prediksi (sigmoid atau softmax), dan label prediksi (`round` atau `argmax`).
- `BCEWithLogitsLoss`, `CrossEntropyLoss`, optimizer, fungsi akurasi, dan training/testing loop klasifikasi.
- Mendiagnosis model yang tidak belajar lewat decision boundary, serta menguji model pada data garis lurus.
- Cara memperbaiki model dan perbedaan parameter dengan hyperparameter.
- Non-linearitas: ReLU, sigmoid, dan model yang memisahkan data melingkar.
- Klasifikasi multiclass dengan `make_blobs`, softmax, dan `argmax`; pemecahan error tipe data dan bentuk.
- Metrik klasifikasi: akurasi, precision, recall, F1-score, confusion matrix, dan `torchmetrics`.
