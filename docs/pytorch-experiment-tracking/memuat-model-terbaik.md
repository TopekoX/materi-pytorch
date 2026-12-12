# Memuat Model Terbaik

## Learning objectives

- Memuat model terbaik dari file `state_dict`.
- Memeriksa ukuran file model.
- Membuat prediksi pada gambar uji dengan `pred_and_plot_image`.

Kini bagian yang menyenangkan: memuat model terbaik dan membuat prediksi. Seperti di bab transfer learning, prediksi dibuat pada gambar dari data uji.

## Memuat model

Model terbaik kita adalah EfficientNet_B2 dengan data 20% dan 10 epoch. Path-nya sesuai pola penamaan file yang kita pakai saat menyimpan:

```python
best_model_path = "models/07_effnetb2_data_20_percent_10_epochs.pth"
```

`save_model` menyimpan **state dictionary**, jadi kita buat dulu instance baru EfficientNet_B2 lewat fungsi kita, lalu memuat state dictionary-nya:

```python
# Buat instance baru EfficientNet_B2
best_model = create_effnetb2()

# Muat state dictionary yang tersimpan
best_model.load_state_dict(torch.load(best_model_path))
```

```text title="Output"
<All keys matched successfully>
```

## Ukuran file model

Tujuan Food Vision mini adalah model yang berperforma baik dan bisa berjalan di perangkat seluler atau peramban (di mana orang memotret makanan). Perangkat itu terbatas komputasinya,
jadi cek ukuran file model:

```python
from pathlib import Path

# Ukuran dalam byte, lalu dikonversi ke megabyte
effnetb2_model_size = Path(best_model_path).stat().st_size // (1024 * 1024)
print(f"EfficientNet_B2 feature extractor model size: {effnetb2_model_size} MB")
```

Pada percobaan sumber, hasilnya sekitar 29 MB. Tidak sebesar gigabyte, dan tidak terlalu kecil sehingga performanya turun. Menurut sumber, ukuran ini cocok untuk dilanjutkan; nanti bisa dicoba apakah
benar-benar bisa dipakai di bab lain.

## Prediksi pada gambar uji

Fungsi `pred_and_plot_image` dari bab sebelumnya sudah ditaruh di skrip `predictions.py` di folder going modular, jadi cukup diimpor tanpa menulis ulang puluhan baris kode:

```python
from going_modular.going_modular.predictions import pred_and_plot_image
import random

num_images_to_plot = 3
test_image_path_list = list(Path(data_20_percent_path / "test").glob("*/*.jpg"))   # semua path gambar uji
test_image_path_sample = random.sample(population=test_image_path_list,
                                       k=num_images_to_plot)                       # ambil sampel acak

# Prediksi dan plot
for image_path in test_image_path_sample:
    pred_and_plot_image(model=best_model,
                        image_path=image_path,
                        class_names=class_names,
                        image_size=(224, 224))
```

Setiap gambar ditampilkan dengan label prediksi dan probabilitasnya. Gambar yang terambil acak, jadi tampilannya berbeda tiap dijalankan. Pada percobaan sumber, sebagian besar prediksi benar dan sesekali ada yang salah
(sekitar satu salah dari belasan gambar), sesuai akurasi uji sekitar 95%. Jalankan beberapa kali untuk merasakan kualitas modelnya.

**Tantangan:** coba prediksi pada gambar kustom di sub-bab berikutnya.

## Ringkasan

- `save_model` menyimpan `state_dict`; untuk memuatnya buat instance model baru lalu `load_state_dict(torch.load(...))`.
- Model terbaik berukuran sekitar 29 MB pada percobaan sumber, cukup kecil untuk tujuan Food Vision mini.
- `pred_and_plot_image` diimpor dari `predictions.py` agar tidak menulis ulang kode.
