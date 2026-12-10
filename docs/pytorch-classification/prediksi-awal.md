# Prediksi Awal

## Learning objectives

- Membuat prediksi dengan model yang belum dilatih.
- Menyadari bahwa prediksi dan label harus dalam format yang sama.
- Memahami mengapa output model belum bisa dibandingkan langsung dengan label.

Sebelum melatih model, lihat dulu seperti apa prediksinya. Parameternya acak, jadi prediksinya pasti buruk.

## Membuat prediksi

Data uji harus berada di device yang sama dengan model, karena PyTorch menghitung di satu device. Pakai juga
`torch.inference_mode()`, seperti yang sudah biasa kita lakukan untuk prediksi.

```python
# Prediksi dengan model yang belum dilatih
with torch.inference_mode():
    untrained_preds = model_0(X_test.to(device))

print(f"Length of predictions: {len(untrained_preds)}, Shape: {untrained_preds.shape}")
print(f"Length of test samples: {len(y_test)}, Shape: {y_test.shape}")
print(f"\nFirst 10 predictions:\n{untrained_preds[:10]}")
print(f"\nFirst 10 test labels:\n{y_test[:10]}")
```

```text title="Output"
Length of predictions: 200, Shape: torch.Size([200, 1])
Length of test samples: 200, Shape: torch.Size([200])
```

(Dua baris pertama deterministik. Baris sisanya menampilkan nilai acak yang berbeda di tiap lingkungan.)

Jumlahnya sama (200), tetapi bentuknya berbeda: prediksi berbentuk `[200, 1]` sedangkan label `[200]`. Jangan
bingung antara `X_test.shape` (`[200, 2]`) dan `y_test.shape`. Saat memeriksa, bandingkan fitur dengan fitur dan
label dengan label.

Jika kamu lupa `torch.inference_mode()`, tensor hasilnya memuat `grad_fn` (pelacakan gradien). Itu kebiasaan yang kurang
baik untuk prediksi. Dengan `inference_mode()`, hal itu hilang.

## Prediksi dan label belum sebanding

Prediksinya jauh dari label ideal, dan lebih mendasar lagi, **formatnya berbeda**:

- Label adalah bilangan bulat, 0 atau 1.
- Prediksi adalah bilangan desimal (*float*) acak, bukan 0 atau 1.

Jika dibulatkan dengan `torch.round`, hampir semuanya menjadi 0. Dengan hanya dua kemungkinan (seperti kepala atau ekor),
akurasi yang diharapkan sekitar 50%.

Saat membuat dan mengevaluasi model, kita ingin prediksi dalam format yang sama dengan label. Langkah-langkah untuk
mencapainya dibahas nanti.

## Yang bisa disimpulkan

- `nn.Sequential` hanyalah cara lebih sederhana untuk membuat model yang melewati layer secara berurutan. Pada subclass,
  kita bebas membuat komputasi maju sekreatif apa pun.
- PyTorch membuat tensor `weight` dan `bias` sesuai bentuk layer. Jika layernya sangat banyak, PyTorch tetap membuat
  semua angka acak itu otomatis. Karena angkanya acak, prediksi awal buruk.
- Sebelum model bisa belajar, perlu dipilih loss function dan optimizer, lalu dibuat training loop.

## Ringkasan

- Prediksi dengan model yang belum dilatih buruk karena parameternya acak.
- Pindahkan data ke device yang sama dengan model, dan pakai `inference_mode()`.
- Prediksi (`[200, 1]`, desimal) dan label (`[200]`, 0 atau 1) belum berformat sama.
