# Confusion Matrix

## Learning objectives

- Membuat confusion matrix dengan `torchmetrics`.
- Memplotnya dengan `mlxtend`.
- Membaca confusion matrix untuk menemukan kelas yang sering tertukar.

Dengan 10.000 prediksi, kita bandingkan prediksi dengan label target pada data uji. Itulah inti evaluasi model: membandingkan prediksi
dengan target.

## Membuat confusion matrix

```python
from torchmetrics import ConfusionMatrix
from mlxtend.plotting import plot_confusion_matrix

# 2. Siapkan instance confusion matrix dan bandingkan prediksi dengan target
confmat = ConfusionMatrix(num_classes=len(class_names), task="multiclass")
confmat_tensor = confmat(preds=y_pred_tensor,
                         target=test_data.targets)

# 3. Plot confusion matrix
fig, ax = plot_confusion_matrix(
    conf_mat=confmat_tensor.numpy(),  # matplotlib bekerja dengan NumPy
    class_names=class_names,          # label baris dan kolom
    figsize=(10, 7)
)
```

- `ConfusionMatrix` menerima jumlah kelas (kita punya sepuluh, tercantum di `class_names`). Versi `torchmetrics` yang lebih baru
  juga meminta `task="multiclass"`.
- Instance dipanggil seperti loss function: `preds` berisi prediksi (`y_pred_tensor`) dan `target` berisi label sebenarnya dari `test_data.targets`
  (atribut `targets` pada dataset berisi label).
- Hasilnya adalah tensor confusion matrix. Untuk tampilan lebih bagus, `plot_confusion_matrix` dari `mlxtend` memplotnya. Matplotlib
  bekerja dengan NumPy, jadi tensor diubah dengan `.numpy()`.
- `figsize=(10, 7)` adalah ukuran yang cocok untuk Colab.

## Membaca confusion matrix

Sumbu horizontal adalah **label prediksi**, sumbu vertikal adalah **label sebenarnya**. Confusion matrix yang ideal punya diagonal yang gelap
(semua nilai ada di diagonal) dan tidak ada nilai di luarnya, karena itu berarti label prediksi selalu sama dengan label sebenarnya.

Pada hasil di sini diagonalnya jelas gelap. Nilai di luar diagonal yang tertinggi menunjukkan kebingungan model:

- Memprediksi **shirt** padahal sebenarnya **T-shirt/top**. Ini sesuai dengan yang kita lihat pada plot prediksi (dan sebaliknya).
- Memprediksi **shirt** padahal sebenarnya **coat**.
- Memprediksi **pullover** padahal sebenarnya **coat**, atau **shirt**.
- Memprediksi **sneaker** padahal sebenarnya **ankle boot**: dua jenis sepatu yang tertukar.

Pakaian seperti ini memang bisa tampak mirip, dan itu membuat kita bertanya: apakah labelnya membingungkan? Bisakah dikembangkan? Confusion matrix
membantu memeriksa secara visual apakah kesalahan model masuk akal.

Confusion matrix adalah salah satu cara paling kuat untuk memvisualisasikan prediksi model klasifikasi. Untuk metrik klasifikasi yang lebih banyak,
lihat dokumentasi `torchmetrics`.

## Ringkasan

- Buat confusion matrix dengan `torchmetrics.ConfusionMatrix` dan plot dengan `mlxtend.plotting.plot_confusion_matrix`.
- Bandingkan `y_pred_tensor` dengan `test_data.targets`.
- Diagonal gelap berarti prediksi benar. Nilai di luar diagonal menunjukkan kelas yang sering tertukar.
