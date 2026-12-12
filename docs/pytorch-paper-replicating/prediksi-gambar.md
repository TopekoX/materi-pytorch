# Prediksi Gambar Kustom

## Learning objectives

- Memakai ViT pre-trained untuk memprediksi gambar di luar dataset.

## Kenapa gambar kustom?

Data uji masih berasal dari dataset yang sama. Gambar milik sendiri adalah ujian yang lebih nyata: begitulah model akan dipakai orang.

## Kodenya

```python
import requests
from going_modular.going_modular.predictions import pred_and_plot_image

custom_image_path = image_path / "04-pizza-dad.jpeg"

# Unduh bila belum ada (pakai link "raw" GitHub)
if not custom_image_path.is_file():
    with open(custom_image_path, "wb") as f:
        request = requests.get("https://raw.githubusercontent.com/mrdbourke/pytorch-deep-learning/main/images/04-pizza-dad.jpeg")
        f.write(request.content)

pred_and_plot_image(model=pretrained_vit,
                    image_path=custom_image_path,
                    class_names=class_names)
```

Penjelasan:

- `if not ... is_file()` mencegah mengunduh berulang.
- `"wb"` artinya menulis berkas dalam mode **biner**, sebab gambar bukan teks.
- Link **raw** memberi berkas aslinya, bukan halaman web GitHub.
- `pred_and_plot_image` dari skrip `predictions.py` memuat gambar, mentransformasinya, memprediksi, lalu menampilkannya dengan label dan probabilitas.

## Hasilnya

Model memprediksi **pizza** dengan probabilitas sangat tinggi, sekitar 0,98 (angka persisnya bisa berbeda).

Coba juga dengan gambarmu sendiri. Ingat, model hanya mengenal tiga kelas: gambar apa pun akan dipaksa masuk ke pizza, steak, atau sushi.

## Ringkasan

- ViT pre-trained memprediksi gambar kustom dengan yakin.
