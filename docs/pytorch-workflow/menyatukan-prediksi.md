# Menyatukan (4): Prediksi

## Learning objectives

- Membuat prediksi dengan model terlatih di device target.
- Memahami error saat mengubah tensor GPU menjadi NumPy.
- Memplot prediksi dengan memindahkan tensor ke CPU.

Loss yang turun dan parameter yang mendekati nilai ideal itu bagus. Namun yang paling kita pedulikan adalah
bagaimana prediksinya. Mari buat prediksi dan plot.

## Membuat prediksi

Setiap kali membuat prediksi (*inference*), model dalam mode evaluasi. Setiap kali training, mode training.

```python
# Mode evaluasi
model_1.eval()

# Prediksi pada data uji
with torch.inference_mode():
    y_preds = model_1(X_test)

y_preds
```

```text title="Output"
tensor([[0.8600],
        [0.8739],
        [0.8878],
        [0.9018],
        [0.9157],
        [0.9296],
        [0.9436],
        [0.9575],
        [0.9714],
        [0.9854]], device='cuda:0')
```

Tensor hasilnya menampilkan `device='cuda:0'` jika kamu memakai GPU. Penyebabnya, model dan data uji sudah dipindahkan
ke device target, jadi prediksinya juga ada di sana. Nilai prediksinya bergantung pada hasil training.

## Error saat plot

Kalau langsung memakai `plot_predictions`:

```python
plot_predictions(predictions=y_preds)
```

kamu akan mendapat error saat GPU dipakai:

```
TypeError: can't convert cuda:0 device type tensor to numpy.
```

Penyebabnya: `plot_predictions` memakai `matplotlib`, dan `matplotlib` bekerja dengan **NumPy**, bukan PyTorch.
NumPy berbasis CPU, sedangkan prediksi kita ada di GPU. Pesan error-nya memberi petunjuk: panggil `Tensor.cpu()` untuk
menyalin tensor ke memori host terlebih dulu.

```python
plot_predictions(predictions=y_preds.cpu())
```

![Prediksi model_1 setelah training](../assets/images/plot-prediksi-v2.svg)

Sekarang titik merah (prediksi) hampir persis menimpa titik hijau (data uji). Angka persisnya mungkin sedikit
berbeda di tempatmu, tetapi arahnya seharusnya sama: titik merah menimpa titik hijau, atau meleset sedikit saja.

Berkat backpropagation dan gradient descent, parameter acak model telah bergeser sampai sedekat mungkin dengan parameter
ideal. Prediksinya pun sangat baik.

## Tantangan

Kita belum selesai. Bagaimana jika notebook terputus sekarang? Model hilang. Karena itu langkah berikutnya adalah
menyimpan dan memuat model terlatih. Coba kerjakan sendiri dulu dengan melihat kembali sub-bab Simpan Model dan Muat
Model: simpan `state_dict` dari `model_1` lalu muat kembali.

## Ringkasan

- Gunakan `model.eval()` dan `torch.inference_mode()` untuk prediksi.
- Prediksi berada di device yang sama dengan model dan data.
- `matplotlib` memakai NumPy yang berbasis CPU, jadi panggil `.cpu()` sebelum memplot tensor dari GPU.
- Prediksi `model_1` hampir menimpa data uji.
