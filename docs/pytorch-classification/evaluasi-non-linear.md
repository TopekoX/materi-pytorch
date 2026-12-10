# Evaluasi Model Non-Linear

## Learning objectives

- Membuat prediksi dari model non-linear dan membandingkan formatnya dengan label.
- Memvisualisasikan decision boundary model dengan dan tanpa non-linearitas.
- Mencoba memperbaiki `model_3` sebagai latihan.

Angka di layar saja belum cukup. Sama seperti sebelumnya: *visualize, visualize, visualize*.

## Prediksi

```python
model_3.eval()
with torch.inference_mode():
    y_preds = torch.round(torch.sigmoid(model_3(X_test))).squeeze()

y_preds[:10], y_test[:10]
```

Saat mengevaluasi, prediksi harus berformat sama dengan label asli: membandingkan "apel dengan apel". Keduanya
berupa float dan berada di device yang sama. Kesalahan `squeeze()` pada sub-bab sebelumnya mengingatkan bahwa error bentuk
adalah masalah paling umum di deep learning.

## Decision boundary

Bandingkan `model_1` (tanpa non-linearitas) dengan `model_3` (dengan non-linearitas):

```python
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.title("Train")
plot_decision_boundary(model_1, X_train, y_train)  # tanpa non-linearitas
plt.subplot(1, 2, 2)
plt.title("Test")
plot_decision_boundary(model_3, X_test, y_test)    # dengan non-linearitas
```

`plt.subplot(baris, kolom, indeks)` menentukan posisi plot. Di balik layar, `plot_decision_boundary` membuat prediksi
dengan model pada data, lalu menggambarnya.

Hasilnya: boundary `model_3` melengkung dan jauh lebih baik daripada garis lurus `model_1`, meski belum sempurna
(akurasi uji sekitar 79% pada percobaan di sini; angkamu bisa berbeda).

## Tantangan

Perbaiki `model_3` agar akurasi data uji melebihi 80%. Petunjuk dari sub-bab "Memperbaiki Model":

- Tambah layer (dengan fungsi aktivasi di atasnya).
- Tambah hidden unit.
- Latih lebih lama.
- Turunkan learning rate, misalnya ke 0.01.

Prinsip ilmuwan data: eksperimen, eksperimen, eksperimen.

## Ringkasan

- Prediksi harus berformat sama dengan label sebelum dibandingkan.
- Decision boundary `model_3` melengkung, jauh lebih baik daripada model linear.
- Memperbaiki model = eksperimen dengan hyperparameter.
