# Evaluasi Multiclass

## Learning objectives

- Membuat prediksi dari model multiclass yang sudah dilatih.
- Memvisualisasikan decision boundary multiclass.
- Memahami data yang *linearly separable* dan mengapa non-linearitas tetap berguna.

## Membuat prediksi

```python
model_4.eval()
with torch.inference_mode():
    y_logits = model_4(X_blob_test)

# Logit -> probabilitas prediksi
y_pred_probs = torch.softmax(y_logits, dim=1)

# Probabilitas -> label prediksi
y_preds = torch.argmax(y_pred_probs, dim=1)

y_preds[:10], y_blob_test[:10]
```

Indeks dengan nilai terbesar pada `y_pred_probs` adalah kelas prediksi. `torch.argmax(y_pred_probs, dim=1)` dan
`y_pred_probs.argmax(dim=1)` sama saja. Sekarang bentuknya sama dengan `y_blob_test`, jadi bisa dibandingkan. Sebagian besar
prediksi sudah cocok dengan label.

## Visualisasi

```python
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.title("Train")
plot_decision_boundary(model_4, X_blob_train, y_blob_train)
plt.subplot(1, 2, 2)
plt.title("Test")
plot_decision_boundary(model_4, X_blob_test, y_blob_test)
```

Model memisahkan data hampir sempurna. Beberapa titik sulit karena berada di tengah kelompok lain, jadi wajar bila tidak
sempurna.

## Apakah butuh non-linearitas?

Pertanyaan sebelumnya: bisakah data ini dipisahkan tanpa fungsi non-linear? Coba: komentari `nn.ReLU()` dari model (di
`BlobModel` tadi sudah disiapkan sebagai komentar), buat ulang `model_4`, dan jalankan ulang semua sel (training dan plot).

Hasilnya model **tetap bekerja**. Garis pemisahnya lebih lurus. Itu karena data ini **linearly separable**: cukup
digambar dengan garis lurus. Silakan bandingkan metriknya dengan model ber-ReLU.

Tetapi sebagian besar data di dunia nyata membutuhkan fungsi linear **dan** non-linear, seperti data lingkaran tadi.
Bayangkan model pengenal makanan dari foto: sulit dilakukan hanya dengan garis lurus. Karena PyTorch membuat penambahan
non-linearitas begitu mudah, sebaiknya tetap disertakan. Jika datanya tidak membutuhkan, model tetap baik; jika
membutuhkan, model bisa memakainya. Itulah keindahan jaringan saraf: ia sendiri yang menentukan angka-angka yang paling
mewakili data.

Dengan ini seluruh alur kerja klasifikasi sudah dilalui, dari biner sampai multiclass. Evaluasi model sama pentingnya
dengan membangunnya, jadi sub-bab berikutnya membahas beberapa metrik klasifikasi lain.

## Ringkasan

- Prediksi multiclass: `softmax` lalu `argmax`.
- Data multiclass kita *linearly separable*, jadi model tanpa ReLU pun berhasil.
- Data nyata umumnya butuh non-linearitas, maka ReLU sebaiknya tetap ada.
