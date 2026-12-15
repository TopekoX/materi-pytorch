# Inference Mode

## Learning objectives

- Membuat prediksi dengan model memakai `torch.inference_mode()`.
- Memahami apa yang dimatikan oleh `inference_mode`.
- Mengenal `torch.no_grad()` sebagai alternatif lama.

Sebelum model dilatih, lihat dulu seberapa baik prediksinya sekarang. Kamu mungkin sudah bisa menebak: nilai
parameternya acak, jadi prediksinya pun buruk.

## Membuat prediksi

Model yang ideal menerima `X_test` dan mengembalikan nilai yang sama dengan `y_test`. Saat kita memberi data ke model,
data itu melewati method `forward` yang sudah kita tulis.

```python
with torch.inference_mode():
    y_preds = model_0(X_test)

y_preds
```

```text title="Output"
tensor([[0.3982],
        [0.4049],
        [0.4116],
        [0.4184],
        [0.4251],
        [0.4318],
        [0.4386],
        [0.4453],
        [0.4520],
        [0.4588]])
```

Hasilnya sepuluh nilai prediksi, mengikuti parameter awal model yang acak (seed 42). Bandingkan dengan `y_test`
untuk melihat bahwa prediksinya jauh berbeda:

```python
y_test
```

```text title="Output"
tensor([[0.8600],
        [0.8740],
        [0.8880],
        [0.9020],
        [0.9160],
        [0.9300],
        [0.9440],
        [0.9580],
        [0.9720],
        [0.9860]])
```

!!! note "Mengapa `x` kecil di `forward`?"
    Di `forward` kita menulis `x` kecil, tetapi yang dimasukkan adalah `X_test` kapital. Di kode PyTorch
    yang beredar di internet, `x` kecil memang umum dipakai untuk input pada `forward`.

## Visualisasikan

```python
plot_predictions(predictions=y_preds)
```

![Prediksi sebelum training](../assets/images/plot-prediksi-awal.svg)

Titik merah (prediksi) terletak jauh dari titik hijau (nilai sebenarnya). Wajar, karena parameter awalnya acak.
Model ideal akan menumpuk titik merah tepat di atas titik hijau. Training yang akan menggeser titik merah
mendekati titik hijau.

## Apa itu `torch.inference_mode()`?

`inference_mode()` adalah *context manager*, dipakai dengan `with`. Prediksi juga disebut **inference**. Dua istilah
itu dipakai bergantian.

Kita bisa saja memanggil `model_0(X_test)` tanpa `inference_mode`, dan nilai prediksinya mirip. Bedanya,
tanpa `inference_mode` keluaran tensor memuat `grad_fn`, sedangkan dengan `inference_mode` tidak.

Ini terkait `requires_grad=True`: saat training, PyTorch melacak gradien parameter agar bisa dipakai oleh
gradient descent dan backpropagation. Saat membuat prediksi kita tidak sedang training, jadi pelacakan itu
tidak diperlukan. `inference_mode` **mematikan** pelacakan gradien dan hal-hal lain yang hanya berguna saat training.

Manfaatnya: PyTorch menyimpan lebih sedikit data di memori, sehingga prediksi bisa lebih cepat, terutama pada
dataset besar. Dengan dataset kecil seperti ini bedanya belum terasa, tetapi biasakan sejak awal.

### Bagaimana kalau tanpa `inference_mode()`?

Mari lihat langsung perbedaannya. Tanpa `with torch.inference_mode()`:

```python
y_preds = model_0(X_test)
y_preds
```

```text title="Output"
tensor([[0.3982],
        [0.4049],
        [0.4116],
        [0.4184],
        [0.4251],
        [0.4318],
        [0.4386],
        [0.4453],
        [0.4520],
        [0.4588]], grad_fn=<AddBackward0>)
```

Nilainya **sama persis**. Yang berbeda adalah tambahan `grad_fn=<AddBackward0>` di ujung. Itu tanda bahwa
tensor ini masih terhubung ke *computation graph*, yaitu catatan semua operasi yang dilakukan, yang dibutuhkan
PyTorch untuk menghitung gradien saat `loss.backward()`. Karena kita hanya membuat prediksi dan tidak akan
memanggil `backward()`, catatan itu sia-sia. Dampaknya:

1. **Memori lebih boros.** PyTorch menyimpan nilai-nilai antara untuk keperluan backward.
2. **Lebih lambat.** Ada pekerjaan tambahan untuk mencatat setiap operasi. Pada model besar selisihnya terasa.
3. **Maksud kode kurang jelas.** Dengan `with torch.inference_mode():`, pembaca langsung tahu blok ini
   hanya untuk prediksi, bukan training.
4. **Bisa menimbulkan error di langkah berikutnya.** Tensor yang masih memiliki gradien tidak bisa langsung
   diubah menjadi array NumPy, padahal hasil prediksi biasanya di-*plot* dengan matplotlib:

    ```python
    y_preds.numpy()
    ```

    ```text title="Output"
    RuntimeError: Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.
    ```

    Tanpa `inference_mode`, kamu harus menulis `y_preds.detach().numpy()`. `detach()` memutus tensor dari graph,
    tetapi graph-nya sudah terlanjur dibangun, jadi tidak menghemat memori maupun waktu.

!!! note "`inference_mode()` bukan `model.eval()`"
    Keduanya berbeda. `model.eval()` mengubah perilaku layer tertentu, seperti Dropout dan BatchNorm.
    `inference_mode()` hanya mematikan pelacakan gradien. Model sederhana kita belum punya layer semacam itu,
    tetapi pada model yang punya, biasanya keduanya dipakai bersamaan (lihat bagian testing loop).

### `torch.no_grad()`

Kamu juga akan menemukan kode lama yang memakai `torch.no_grad()`:

```python
with torch.no_grad():
    y_preds = model_0(X_test)
```

Hasilnya mirip. `inference_mode` relatif baru dan punya beberapa keunggulan dibanding `no_grad`, sehingga
**`inference_mode` yang disarankan** untuk membuat prediksi.

## Ringkasan

- Prediksi dengan model: `with torch.inference_mode(): y_preds = model_0(X_test)`.
- Model yang belum dilatih menghasilkan prediksi buruk karena parameternya acak.
- `inference_mode` mematikan pelacakan gradien, sehingga lebih hemat memori dan lebih cepat.
- Tanpa `inference_mode`, nilai prediksi sama, tetapi tensor memuat `grad_fn`, memori lebih boros, dan `.numpy()` gagal kecuali memakai `.detach()`.
- `torch.no_grad()` serupa dan sering ditemui di kode lama, tetapi `inference_mode` lebih disarankan.
