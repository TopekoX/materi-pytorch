# Fungsi Predict

## Learning objectives

- Menulis fungsi `predict` untuk Gradio.
- Mengujinya pada gambar acak.

## Kode fungsi

```python
from typing import Tuple, Dict

def predict(img) -> Tuple[Dict, float]:
    """Transforms and performs a prediction on img and returns prediction and time taken.
    """
    # Mulai timer
    start_time = timer()

    # Transform gambar dan tambah dimensi batch
    img = effnetb2_transforms(img).unsqueeze(0)

    # Mode evaluasi dan inference mode
    effnetb2.eval()
    with torch.inference_mode():
        # Logit menjadi probabilitas
        pred_probs = torch.softmax(effnetb2(img), dim=1)

    # Dictionary {nama kelas: probabilitas}
    pred_labels_and_probs = {class_names[i]: float(pred_probs[0][i]) for i in range(len(class_names))}

    # Hitung waktu prediksi
    pred_time = round(timer() - start_time, 4)

    return pred_labels_and_probs, pred_time
```

Penjelasan:

- `-> Tuple[Dict, float]` adalah **type hint**: fungsi mengembalikan sepasang nilai, dictionary dan angka desimal.
- Baris dictionary memakai **dictionary comprehension**: untuk setiap indeks `i`, nama kelas ke-`i` dipasangkan dengan probabilitas ke-`i`.
- `pred_probs[0]` mengambil baris pertama, karena batch kita hanya berisi satu gambar.
- `float(...)` mengubah tensor menjadi angka Python biasa.

## Menguji fungsi

```python
import random
from PIL import Image

test_data_paths = list(Path(test_dir).glob("*/*.jpg"))
random_image_path = random.sample(test_data_paths, k=1)[0]

image = Image.open(random_image_path)
print(f"[INFO] Predicting on image at path: {random_image_path}\n")

pred_dict, pred_time = predict(img=image)
print(f"Prediction label and probability dictionary: \n{pred_dict}")
print(f"Prediction time: {pred_time} seconds")
```

`random.sample(..., k=1)` mengambil satu path secara acak (hasilnya list, maka `[0]`). Jalankan beberapa kali: hasilnya berbeda-beda,
dan kelas dengan probabilitas tertinggi umumnya sesuai nama folder gambarnya.

## Ringkasan

- `predict` menerima gambar PIL dan mengembalikan probabilitas serta waktu.
- Uji fungsi secara terpisah dulu sebelum dipasang ke Gradio.
