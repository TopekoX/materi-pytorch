# Fungsi Prediksi dan Plot

## Learning objectives

- Merangkum langkah prediksi gambar kustom dalam satu fungsi.
- Menampilkan gambar bersama label dan probabilitas prediksinya.
- Membandingkan prediksi `model_0` dan `model_1` secara kualitatif.

Ide fungsinya: menerima model terlatih dan path gambar, lalu memprediksi dan memplot gambar beserta prediksinya. Banyak cara membuatnya; ini salah satunya.

## Parameter

- `model`: model PyTorch (idealnya sudah dilatih).
- `image_path`: path gambar (string).
- `class_names`: list nama kelas agar label bisa ditampilkan sebagai string (bawaan `None`).
- `transform`: transformasi untuk gambar (bawaan `None`).
- `device`: device target.

## Kodenya

```python
def pred_and_plot_image(model: torch.nn.Module,
                        image_path: str,
                        class_names: List[str] = None,
                        transform=None,
                        device: torch.device = device):
    """Memprediksi gambar target dengan model terlatih, lalu memplot gambar dan prediksinya."""

    # 1. Muat gambar dan ubah ke float32 (str() agar path apa pun diterima)
    target_image = torchvision.io.read_image(str(image_path)).type(torch.float32)

    # 2. Skala nilai piksel ke 0-1
    target_image = target_image / 255.

    # 3. Terapkan transformasi jika ada
    if transform:
        target_image = transform(target_image)

    # 4. Pastikan model ada di device target
    model.to(device)

    # 5. Prediksi
    model.eval()
    with torch.inference_mode():
        # Tambah dimensi batch di posisi ke-0
        target_image = target_image.unsqueeze(dim=0)

        # Prediksi (logit mentah); gambar juga harus di device yang benar
        target_image_pred = model(target_image.to(device))

    # 6. Logit -> probabilitas -> label
    target_image_pred_probs = torch.softmax(target_image_pred, dim=1)
    target_image_pred_label = torch.argmax(target_image_pred_probs, dim=1)

    # 7. Plot gambar dengan prediksi dan probabilitasnya
    plt.imshow(target_image.squeeze().permute(1, 2, 0))   # buang dimensi batch, kanal ke belakang
    if class_names:
        title = f"Pred: {class_names[target_image_pred_label.cpu()]} | Prob: {target_image_pred_probs.max().cpu():.3f}"
    else:
        title = f"Pred: {target_image_pred_label} | Prob: {target_image_pred_probs.max().cpu():.3f}"
    plt.title(title)
    plt.axis(False);
```

Poin penting:

- Fungsi ini mereplikasi semua langkah pada beberapa sub-bab sebelumnya. Ukurannya besar, tetapi setelah ditulis, kita bisa memberinya gambar sebanyak apa pun.
- Fungsi dibuat generik: `transform` bersifat opsional karena tidak semua data perlu ditransformasi.
- Dimensi batch ditambahkan sebelum prediksi (tanpa itu muncul error bentuk), dan dibuang lagi dengan `squeeze()` saat memplot.
- Matplotlib tidak bisa bekerja dengan data di GPU, jadi label dan probabilitas yang dipakai di judul harus dipindah ke CPU dengan `.cpu()`. (Jika `.cpu()` salah letak, muncul
  error seperti `has no attribute cpu`; pastikan dipanggil pada tensornya.)

## Mencobanya

```python
pred_and_plot_image(model=model_1,
                    image_path=custom_image_path,
                    class_names=class_names,
                    transform=custom_image_transform,
                    device=device)
```

Gambar tampil dengan judul `Pred: pizza` beserta probabilitasnya: prediksi yang benar. Gambarnya berpiksel kasar karena diperkecil menjadi 64 × 64, dan modelnya sebenarnya berkinerja buruk,
jadi hasil ini hampir sama dengan tebakan. Coba dengan gambarmu sendiri (dan model lain).

Hal menarik: walau secara kuantitatif `model_1` lebih buruk, secara kualitatif ia menebak dengan benar pada gambar ini. Itulah gunanya **visualisasi**: visualize, visualize, visualize. Sebaliknya,
`model_0` yang secara metrik lebih baik justru salah menebak gambar ini, dengan probabilitas prediksi yang rendah.

## Ringkasan

- `pred_and_plot_image` menggabungkan: muat gambar, ubah tipe, skala, transformasi, dimensi batch, device, prediksi, softmax, argmax, dan plot.
- Pindahkan tensor ke CPU sebelum dipakai Matplotlib.
- Metrik kuantitatif dan pemeriksaan kualitatif (visual) sama-sama diperlukan.
