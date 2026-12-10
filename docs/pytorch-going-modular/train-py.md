# Membuat train.py

## Learning objectives

- Menyusun `train.py` yang memakai semua skrip lain.
- Memahami cara mengimpor skrip yang berada di direktori yang sama.
- Melatih model dengan satu perintah dari command line.

Kita sudah punya empat skrip: `data_setup.py`, `engine.py`, `model_builder.py`, dan `utils.py`. Sekarang kita buat `train.py` yang memakai semuanya untuk melatih model PyTorch.
Fungsinya mereplikasi seluruh isi notebook Custom Datasets dalam satu perintah.

Kode di notebook cell mode melakukan: mengatur seed, jumlah epoch, membuat TinyVGG, loss dan optimizer, menghitung waktu, melatih dengan fungsi `train`, lalu menyimpan model.
Di `train.py` kita ganti bagian-bagian itu dengan fungsi dari skrip lain.

## Isi skrip

```python
%%writefile going_modular/train.py
"""
Melatih model klasifikasi gambar PyTorch dengan kode device-agnostic.
"""
import os
import torch
from torchvision import transforms
from timeit import default_timer as timer
import data_setup, engine, model_builder, utils

# Atur hyperparameter
NUM_EPOCHS = 5
BATCH_SIZE = 32
HIDDEN_UNITS = 10
LEARNING_RATE = 0.001

# Atur direktori
train_dir = "data/pizza_steak_sushi/train"
test_dir = "data/pizza_steak_sushi/test"

# Kode device-agnostic
device = "cuda" if torch.cuda.is_available() else "cpu"

# Buat transformasi
data_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

# Buat DataLoader dan ambil nama kelas (dengan bantuan data_setup.py)
train_dataloader, test_dataloader, class_names = data_setup.create_dataloaders(
    train_dir=train_dir,
    test_dir=test_dir,
    transform=data_transform,
    batch_size=BATCH_SIZE
)

# Buat model (dengan bantuan model_builder.py)
model = model_builder.TinyVGG(
    input_shape=3,
    hidden_units=HIDDEN_UNITS,
    output_shape=len(class_names)
).to(device)

# Loss function dan optimizer
loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Mulai timer
start_time = timer()

# Mulai training (dengan bantuan engine.py)
engine.train(model=model,
             train_dataloader=train_dataloader,
             test_dataloader=test_dataloader,
             loss_fn=loss_fn,
             optimizer=optimizer,
             epochs=NUM_EPOCHS,
             device=device)

# Akhiri timer
end_time = timer()
print(f"[INFO] Total training time: {end_time - start_time:.3f} seconds")

# Simpan model (dengan bantuan utils.py)
utils.save_model(model=model,
                 target_dir="models",
                 model_name="05_going_modular_script_mode_tinyvgg_model.pth")
```

Hal penting:

- **Impor.** Karena `train.py` berada di dalam direktori `going_modular`, kita bisa langsung `import data_setup, engine, model_builder, utils` tanpa menulis `from going_modular import ...`.
- **Hyperparameter** diletakkan di bagian atas agar mudah diubah. Nilainya bisa dijadikan *argument flag* (lihat latihan).
- **Kode device-agnostic** cukup ditulis sekali; semua fungsi lain mengikutinya.
- **Transformasi** dibuat di `train.py` karena sederhana (resize lalu `ToTensor`). Jika ingin banyak transformasi, bisa dibuat file `transforms.py` tersendiri.
- Pembuatan data, model, loop training, dan penyimpanan masing-masing hanya satu pemanggilan fungsi dari skrip yang sudah kita buat.

## Menjalankan dengan satu baris

```python
!python going_modular/train.py
```

Skrip berjalan tanpa error: progress bar dan hasil tiap epoch dicetak, lalu model disimpan ke direktori `models` (folder itu dibuat otomatis oleh `save_model`). Inilah tujuan awal bab ini:
melatih model dengan satu baris perintah, yang memakai semua kode yang kita tulis di bab-bab sebelumnya.

## Struktur akhir

```text
data/               # data klasifikasi gambar standar
going_modular/      # lima skrip: data_setup, engine, model_builder, train, utils
models/             # model-model terlatih
```

Struktur ini bisa disesuaikan:

- folder data: data apa pun yang kamu kerjakan,
- `data_setup.py`: kode apa pun yang dibutuhkan untuk menyiapkan data,
- `engine.py`: loop training dan testing biasanya mirip karena langkahnya serupa,
- `model_builder.py`: bisa berisi model PyTorch apa pun yang cocok dengan datamu,
- `utils.py`: hanya ada satu utilitas sekarang, tetapi bisa banyak,
- `models`: tempat model tersimpan.

Kemampuan berpindah dari notebook ke skrip Python adalah langkah penting untuk menjadi seorang machine learning engineer.

## Ringkasan

- `train.py` menyatukan `data_setup`, `model_builder`, `engine`, dan `utils` untuk melatih dan menyimpan model.
- Skrip di direktori yang sama diimpor langsung dengan namanya.
- `!python going_modular/train.py` melatih model dengan satu baris.
