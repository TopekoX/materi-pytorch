# Membuat model_builder.py

## Learning objectives

- Memindahkan kode model TinyVGG ke skrip `model_builder.py`.
- Mengimpor kelas model dari skrip dan membuat instance-nya.
- Memverifikasi dengan forward pass sederhana.

Kita pindahkan kode model TinyVGG (sama seperti yang dibangun di bab sebelumnya) ke skrip yang bisa diimpor. Nama file bebas; kadang cukup `model.py`. Di sini `model_builder.py`.

## Menguji `%%writefile`

Skrip Python bisa dijalankan dari command line, misalnya `!python going_modular/model_builder.py`, dan ia menjalankan apa pun yang ada di dalamnya. Nanti kita memakainya untuk `train.py`.

## Isi skrip

Tidak perlu menulis ulang: salin sel kelas `TinyVGG`, tambahkan docstring file dan impor yang dibutuhkan.

```python
%%writefile going_modular/model_builder.py
"""
Berisi kode PyTorch untuk membuat model TinyVGG dari situs CNN Explainer.
"""
import torch
from torch import nn

class TinyVGG(nn.Module):
    """Membuat arsitektur TinyVGG.

    Mereplikasi arsitektur TinyVGG dari situs CNN Explainer di PyTorch.

    Args:
      input_shape: Jumlah kanal input.
      hidden_units: Jumlah hidden unit di antara layer.
      output_shape: Jumlah unit output.
    """
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int) -> None:
        super().__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(input_shape, hidden_units, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=hidden_units * 13 * 13, out_features=output_shape)
        )

    def forward(self, x: torch.Tensor):
        return self.classifier(self.conv_block_2(self.conv_block_1(x)))
```

Impor `torch` dan `nn` wajib ada di dalam skrip. Tanpa impor yang dibutuhkan, kelas akan error saat dipakai.

## Memakai model dari skrip

```python
import torch
from going_modular import model_builder

device = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(42)
model_1 = model_builder.TinyVGG(input_shape=3,
                                hidden_units=10,
                                output_shape=len(class_names)).to(device)
model_1
```

Kita tinggal mengganti `TinyVGG` biasa dengan `model_builder.TinyVGG`. Docstring yang ditulis tampil sebagai bantuan (argumen `input_shape`, `hidden_units`, `output_shape`).

Uji dengan forward pass sederhana: ambil satu batch gambar, ambil satu gambar lalu beri dimensi batch, dan lewatkan ke `model_1` (bukan `model_0` yang dibuat di notebook):

```python
# Ambil satu batch gambar dan label dari DataLoader
image_batch, label_batch = next(iter(train_dataloader))

# Ambil satu gambar dari batch dan ubah bentuknya agar cocok dengan model
img_single, label_single = image_batch[0].unsqueeze(dim=0), label_batch[0]

model_1.eval()
with torch.inference_mode():
    pred = model_1(img_single.to(device))
pred
```

Berhasil: keluarannya adalah logit untuk tiga kelas. Model yang dulu butuh waktu lama untuk ditulis kini cukup diimpor. `model_builder.py` bisa dipakai untuk model PyTorch apa pun
yang kamu tulis dengan pola serupa.

## Alur kerja harian

Alur yang disarankan: eksperimen di notebook (misalnya mencoba fungsi `train_step`, `test_step`, dan `train`), lalu setelah berhasil, simpan ke skrip Python agar bisa dipakai berulang.

## Ringkasan

- `model_builder.py` berisi kelas `TinyVGG` beserta impor dan docstring-nya.
- Impor dengan `from going_modular import model_builder` dan buat model dengan `model_builder.TinyVGG(...)`.
- Verifikasi dengan forward pass sederhana.
