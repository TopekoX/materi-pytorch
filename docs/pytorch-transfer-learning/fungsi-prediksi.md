# Fungsi Prediksi dan Plot

## Learning objectives

- Menulis `pred_and_plot_image` untuk model transfer learning.
- Menyiapkan transformasi bawaan di dalam fungsi.
- Mengikuti sepuluh langkah dari gambar ke prediksi.

Fungsi ini menjalankan rencana pada sub-bab sebelumnya. Ada banyak cara menuliskannya; ini salah satunya.

```python
from typing import List, Tuple
from PIL import Image
import torch
import torchvision
from torchvision import transforms
import matplotlib.pyplot as plt

def pred_and_plot_image(model: torch.nn.Module,
                        image_path: str,
                        class_names: List[str],
                        image_size: Tuple[int, int] = (224, 224),
                        transform: torchvision.transforms = None,
                        device: torch.device = device):
    """Memprediksi gambar target dengan model terlatih lalu memplot gambar dan prediksinya."""

    # 2. Buka gambar dengan PIL
    img = Image.open(image_path)

    # 3. Buat transformasi jika belum diberikan
    if transform is not None:
        image_transform = transform
    else:
        image_transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],   # distribusi yang sama dengan ImageNet
                                 std=[0.229, 0.224, 0.225]),
        ])

    # 4. Pastikan model ada di device target
    model.to(device)

    # 5. Mode evaluasi dan inference mode
    model.eval()
    with torch.inference_mode():
        # 6. Transformasi gambar dan tambah dimensi batch
        transformed_image = image_transform(img).unsqueeze(dim=0)

        # 7. Prediksi (gambar juga harus berada di device target)
        target_image_pred = model(transformed_image.to(device))

    # 8. Logit -> probabilitas prediksi
    target_image_pred_probs = torch.softmax(target_image_pred, dim=1)

    # 9. Probabilitas -> label prediksi
    target_image_pred_label = torch.argmax(target_image_pred_probs, dim=1)

    # 10. Plot gambar dengan label dan probabilitas prediksi
    plt.figure()
    plt.imshow(img)   # gambar asli dari PIL (bukan versi yang sudah ditransformasi)
    plt.title(f"Pred: {class_names[target_image_pred_label]} | Prob: {target_image_pred_probs.max():.3f}")
    plt.axis(False);
```

Penjelasan:

- `transform` bawaannya `None`; jika tidak diberikan, fungsi membuat transformasi manual (sama dengan yang kita tulis sebelumnya). Jadi fungsi bisa memakai transformasi otomatis maupun manual.
- `model.eval()` mematikan layer seperti dropout, dan `torch.inference_mode()` mematikan pelacakan gradien dan hal lain agar inferensi secepat mungkin.
- Dimensi batch ditambahkan dengan `unsqueeze(dim=0)` karena fungsi hanya memproses satu gambar dan model mengharapkan dimensi batch (batch, kanal, tinggi, lebar).
- Gambar dan model harus berada di device yang sama.
- Kita menampilkan gambar asli dari PIL, bukan tensor hasil transformasi, karena Matplotlib akan error pada tensor dengan bentuk yang tidak sesuai.

Fungsi sebesar ini pasti rawan error di percobaan pertama; kita uji di sub-bab berikutnya.

## Ringkasan

- `pred_and_plot_image` merangkum: buka gambar, transformasi, device, mode evaluasi, batch, prediksi, softmax, argmax, plot.
- Jika `transform` tidak diberikan, fungsi membuat transformasi manual dengan normalisasi ImageNet.
- Plot memakai gambar asli agar kompatibel dengan Matplotlib.
