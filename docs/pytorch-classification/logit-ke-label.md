# Logit ke Label

## Learning objectives

- Mengubah keluaran mentah model (logit) menjadi probabilitas prediksi dengan sigmoid.
- Mengubah probabilitas menjadi label dengan pembulatan.
- Memahami *decision boundary* 0.5 pada klasifikasi biner.

Sebelum menulis training loop, ada satu hal yang perlu dijernihkan: bagaimana mengubah keluaran model menjadi label
yang bisa dibandingkan dengan label sebenarnya.

![Dari logit ke label](../assets/images/logits-to-labels.svg)

## Tiga bentuk keluaran

Untuk benar-benar mengevaluasi model, kita ingin membandingkan "apel dengan apel": prediksi harus punya format yang sama
dengan label uji. Alurnya:

1. **Logit**: keluaran mentah model (hasil `forward`), tanpa fungsi aktivasi.
2. **Probabilitas prediksi** (*prediction probabilities*): logit setelah melewati fungsi aktivasi. **Sigmoid** untuk
   klasifikasi biner, **softmax** untuk multiclass. Nilainya antara 0 dan 1.
3. **Label prediksi** (*prediction labels*): probabilitas yang dibulatkan (biner) atau diambil nilai terbesarnya (multiclass,
   dengan `argmax`).

Softmax dibahas nanti. Sekarang kita pakai sigmoid karena datanya biner.

## Lihat logit

Seperti biasa, data uji harus berada di device yang sama dengan model. Kita juga pakai `eval()` dan `inference_mode()`
saat membuat prediksi (dan kembali ke `train()` saat training).

```python
model_0.eval()
with torch.inference_mode():
    y_logits = model_0(X_test.to(device))[:5]

y_logits
```

Ini logit: keluaran mentah model tanpa fungsi aktivasi. Tensornya berada di device `cuda` jika GPU aktif.

!!! note "Layer dan fungsi aktivasi"
    Neural network disusun dari **layer** dan **fungsi aktivasi**. Layer `nn.Linear` menjalankan transformasi linear
    `y = x Aᵀ + b`, yaitu perkalian dengan tensor `weight` (yang ditranspos) ditambah `bias`. Fungsi aktivasi adalah
    langkah terpisah, yang dibahas lebih jelas nanti.

## Logit ke probabilitas

```python
y_pred_probs = torch.sigmoid(y_logits)
y_pred_probs
```

Sekarang nilainya sudah antara 0 dan 1. **Probabilitas prediksi** adalah seberapa yakin model bahwa sampel
termasuk kelas tertentu.

## Probabilitas ke label

Untuk klasifikasi biner, probabilitas dibulatkan. Ini disebut **decision boundary**:

- Jika `y_pred_probs >= 0.5`, maka `y = 1` (kelas 1, misalnya titik merah atau biru).
- Jika `y_pred_probs < 0.5`, maka `y = 0` (kelas 0).

Batas 0.5 adalah yang paling umum, tetapi bisa disesuaikan, misalnya di atas 0.7 untuk kelas 1.

```python
y_preds = torch.round(y_pred_probs)

# Dalam satu langkah penuh
y_pred_labels = torch.round(torch.sigmoid(model_0(X_test.to(device))[:5]))

# Periksa kesamaan
print(torch.eq(y_preds.squeeze(), y_pred_labels.squeeze()))

# Buang dimensi tambahan
y_preds.squeeze()
```

`torch.round` tidak bisa langsung dipakai pada logit. Langkah sigmoid wajib dilakukan lebih dulu agar logit menjadi
probabilitas. Hasilnya sama dengan yang dilakukan dalam satu langkah, dan `squeeze()` membuang dimensi tambahan.

Prediksinya masih buruk karena model memakai bobot acak, tetapi sekarang formatnya sudah sama dengan `y_test`:
nilai 0 atau 1.

## Mengapa langkah ini penting

Loss function kita, `BCEWithLogitsLoss`, meminta **logit** sebagai input. Fungsi akurasi kita membandingkan
**label** dengan label. Karena itu di training loop nanti kita perlu ketiganya: logit untuk loss, serta label
(hasil dari logit lewat probabilitas) untuk akurasi.

## Ringkasan

- Alur keluaran: logit, lalu probabilitas prediksi (sigmoid atau softmax), lalu label prediksi (`round` atau `argmax`).
- Pada klasifikasi biner, probabilitas ≥ 0.5 menjadi kelas 1 dan < 0.5 menjadi kelas 0.
- `torch.round` hanya dipakai setelah sigmoid, bukan pada logit mentah.
- `BCEWithLogitsLoss` meminta logit sebagai input.
