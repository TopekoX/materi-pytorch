# Mengisi data_setup.py

## Learning objectives

- Melengkapi fungsi `create_dataloaders` dan menyimpannya sebagai skrip.
- Memahami parameter `pin_memory` pada DataLoader.
- Mengimpor dan memakai fungsi dari skrip buatan sendiri.

Kita isi logika fungsi yang kemarin baru berupa kerangka. Karena skrip dibuat dengan `%%writefile`, menjalankan ulang sel akan menimpa file (`Overwriting`).

## Kode lengkap

```python
%%writefile going_modular/data_setup.py
"""
Berisi fungsionalitas untuk membuat DataLoader PyTorch
untuk data klasifikasi gambar.
"""
import os

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

NUM_WORKERS = os.cpu_count()

def create_dataloaders(
    train_dir: str,
    test_dir: str,
    transform: transforms.Compose,
    batch_size: int,
    num_workers: int = NUM_WORKERS
):
    """Membuat DataLoader latih dan uji.

    (docstring gaya Google seperti sebelumnya: Args, Returns, Example usage)
    """
    # Buat dataset dengan ImageFolder
    train_data = datasets.ImageFolder(train_dir, transform=transform)
    test_data = datasets.ImageFolder(test_dir, transform=transform)

    # Ambil nama kelas
    class_names = train_data.classes

    # Ubah gambar menjadi DataLoader
    train_dataloader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_dataloader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,   # data uji tidak perlu diacak
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_dataloader, test_dataloader, class_names
```

- Transformasi yang sama dipakai untuk data latih dan uji agar sederhana. Tidak harus selalu begitu.
- Indentasi sangat penting di Python; pastikan isi fungsi menjorok dengan benar.
- Fungsi mengembalikan tiga hal: `train_dataloader`, `test_dataloader`, dan `class_names`.

## Parameter `pin_memory`

Parameter baru: `pin_memory=True`. Menurut dokumentasi `DataLoader`, mengembalikan tensor CUDA pada proses multi-worker tidak disarankan; sebaliknya gunakan *automatic memory pinning*
(`pin_memory=True`) yang mempercepat transfer data ke GPU berkemampuan CUDA.

Penjelasan sederhana: banyak waktu terbuang untuk memindahkan data dari CPU ke GPU. Dengan memory pinning, PyTorch berusaha menyimpan data di tempat yang membuat transfer lebih cepat,
sehingga waktu komputasi tidak terbuang untuk transfer berulang. Pada dataset kecil seperti ini manfaatnya mungkin tidak terasa; lebih berguna pada dataset besar. Kita menyebutnya karena kamu
akan menemuinya dalam kode PyTorch lain.

Bahan tambahan: artikel *Making Deep Learning Go Brrrr From First Principles*, yang menjelaskan bahwa kita ingin memaksimalkan komputasi dan meminimalkan transfer memori (*bandwidth*).

## Memakai skrip

```python
from going_modular import data_setup
```

Setelah diimpor, autocomplete menampilkan `data_setup.create_dataloaders`, dan docstring yang kita tulis muncul sebagai bantuan (itulah gunanya menulis dengan gaya tersebut).

```python
train_dataloader, test_dataloader, class_names = data_setup.create_dataloaders(
    train_dir=train_dir,
    test_dir=test_dir,
    transform=data_transform,   # Resize + ToTensor yang dibuat sebelumnya
    batch_size=32,              # num_workers memakai nilai bawaan
)

class_names
```

```text title="Output"
['pizza', 'steak', 'sushi']
```

Fungsi ini menggantikan beberapa sel yang dulu harus ditulis berulang. Kita bisa menyimpan skrip ini dan mengimpornya di proyek lain cukup dengan memberi path direktori latih dan uji.

Berikutnya, kita lakukan hal yang sama untuk model. Cobalah dulu mengubah sel TinyVGG menjadi skrip `model_builder.py`.

## Ringkasan

- `create_dataloaders` membuat dataset `ImageFolder`, mengambil nama kelas, dan mengembalikan dua DataLoader plus nama kelas.
- `pin_memory=True` mempercepat transfer data ke GPU CUDA.
- Skrip diimpor dengan `from going_modular import data_setup` dan dipakai tanpa menulis ulang kodenya.
