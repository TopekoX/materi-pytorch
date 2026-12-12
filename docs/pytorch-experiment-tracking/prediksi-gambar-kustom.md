# Prediksi Gambar Kustom

## Learning objectives

- Mengunduh gambar kustom dan memprediksinya dengan model terbaik.
- Membaca probabilitas prediksi.

Terakhir, kita coba prediksi pada gambar yang tidak ada di data uji. Seperti di bab sebelumnya, kita memakai foto "pizza dad" (sang ayah yang makan pizza). Kamu juga boleh mengunggah gambarmu sendiri
dan melihat apakah modelnya benar mengenali pizza, steak, atau sushi.

## Mengunduh gambar

```python
import requests
from pathlib import Path

# Folder data dan path gambar
data_path = Path("data/")
custom_image_path = data_path / "04-pizza-dad.jpeg"

# Unduh jika belum ada
if not custom_image_path.is_file():
    with open(custom_image_path, "wb") as f:
        request = requests.get("https://raw.githubusercontent.com/mrdbourke/pytorch-deep-learning/main/images/04-pizza-dad.jpeg")
        print(f"Downloading {custom_image_path}...")
        f.write(request.content)
else:
    print(f"{custom_image_path} already exists, skipping download.")
```

!!! note "Variabel `data_path`"
    Jika muncul error `data_path is not defined`, itu karena `data_path` belum didefinisikan di notebook ini. Tambahkan `data_path = Path("data/")` seperti di atas.

## Memprediksi

```python
pred_and_plot_image(model=best_model,
                    image_path=custom_image_path,
                    class_names=class_names)
```

Modelnya memprediksi **pizza** dengan probabilitas sekitar 0,98 pada percobaan sumber, hampir dua kali lipat probabilitas model EfficientNet_B0 dengan 10% data dan 5 epoch di bab sebelumnya.
Probabilitas yang lebih tinggi hanya berarti model lebih **yakin**, belum tentu lebih benar, tetapi gambar ini memang pizza, dan hasil ini menunjukkan pola yang dipelajari model lebih baik.
Nilai persisnya bisa berbeda di lingkunganmu.

## Yang sudah dikerjakan

Kita mengunduh data, melihat hasil satu eksperimen di TensorBoard, lalu menyusun dan menjalankan delapan eksperimen berbeda dalam beberapa menit dan memilih model terbaik, lalu memakainya
untuk prediksi pada data uji dan gambar kustom. Itu proyek besar pertama yang sudah selesai.

## Ringkasan

- Gambar kustom diunduh dengan `requests`, lalu diprediksi dengan `pred_and_plot_image`.
- Model terbaik memprediksi pizza dengan keyakinan tinggi.
- Probabilitas lebih tinggi berarti model lebih yakin, bukan jaminan lebih benar.
