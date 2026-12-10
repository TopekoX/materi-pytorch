# Prediksi pada Data Uji

## Learning objectives

- Mengambil path gambar acak dari data uji dengan `glob` dan `random.sample`.
- Menjalankan `pred_and_plot_image` pada beberapa gambar.
- Memperbaiki error format string pada tensor.

Kita uji fungsi tadi pada subset acak dari gambar data uji. Gambar-gambar ini belum pernah dilihat model saat training.

## Mengambil path acak

```python
import random
from pathlib import Path

num_images_to_plot = 3
test_image_path_list = list(Path(test_dir).glob("*/*.jpg"))   # semua gambar uji
test_image_path_sample = random.sample(population=test_image_path_list,
                                       k=num_images_to_plot)   # pilih 3 secara acak
```

Pola `*/*.jpg` mencocokkan folder kelas apa pun (pizza, steak, sushi) dan berkas JPEG apa pun di dalamnya. Pastikan ekstensi berkas sesuai dengan datamu. Jumlah semua gambar uji bisa dicek dengan
`len(test_image_path_list)` (75 gambar).

## Memprediksi

```python
for image_path in test_image_path_sample:
    pred_and_plot_image(model=model,
                        image_path=image_path,
                        class_names=class_names,
                        image_size=(224, 224))
```

## Error pertama

Fungsi ini sempat memunculkan error: `unsupported format string passed to Tensor.__format__`. Penyebabnya, `target_image_pred_probs` adalah tensor berisi tiga probabilitas, sedangkan
format `:.3f` pada judul hanya bisa menerima satu angka. Solusinya mengambil nilai maksimumnya:

```python
target_image_pred_probs.max()
```

Itu sudah tercantum pada versi fungsi di sub-bab sebelumnya. Jika kamu mencetak variabel di tengah fungsi (misalnya `print(target_image_pred_probs)`), kamu akan melihat tensornya.

## Hasil

Model sebagian besar menebak gambar acak dengan benar (steak, sushi, pizza), tetapi tidak sempurna: pada beberapa percobaan ada gambar yang salah ditebak, bahkan yang tampak jelas sebagai
sushi atau pizza. Jadi model masih bisa ditingkatkan, tetapi jauh lebih baik daripada TinyVGG. Hasil acak berbeda setiap dijalankan.

Berikutnya, tes yang sebenarnya: memprediksi gambar kustom yang bukan dari data latih maupun data uji.

## Ringkasan

- `Path(test_dir).glob("*/*.jpg")` mengambil semua path gambar uji; `random.sample` memilih sebagian.
- Judul plot memakai `.max()` dari probabilitas agar bisa diformat.
- Model transfer learning menebak sebagian besar gambar uji dengan benar, tetapi masih ada yang salah.
