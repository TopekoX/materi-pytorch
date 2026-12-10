# Magic writefile dan data_setup.py

## Learning objectives

- Memakai magic command `%%writefile` untuk menyimpan isi sel ke file `.py`.
- Membuat direktori `going_modular` lewat kode.
- Menulis docstring gaya Google untuk fungsi `create_dataloaders`.

Ada banyak cara membuat skrip Python. Salah satunya menyalin kode ke file `.py`. Cara yang kita pakai: **magic command Jupyter** `%%writefile`.

## Magic command

Jupyter punya perintah bawaan yang disebut *magic*. Awalan `%` (satu persen) adalah *line magic*, sedangkan `%%` (dua persen) adalah *cell magic* yang berlaku untuk seluruh sel. Google Colab
berjalan di atas Jupyter, sehingga notebook Colab (`.ipynb`) pun mendukungnya. (Jupyter dulu bernama IPython Notebook.)

`%%writefile nama_file` menulis isi sel ke file tersebut. Dengan begitu kode sel yang berguna bisa disimpan sebagai skrip yang bisa dipakai ulang.

## Membuat direktori

Menulis ke `going_modular/data_setup.py` gagal jika direktori `going_modular` belum ada (`No such file or directory`). Buat dengan kode:

```python
import os
os.makedirs("going_modular", exist_ok=True)
```

## Isi data_setup.py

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
    ...
```

- Docstring di awal file menjelaskan apa isi skrip bagi siapa pun yang memakainya.
- Skrip harus mengimpor semua modul yang dibutuhkannya sendiri.
- `NUM_WORKERS = os.cpu_count()` memberi nilai bawaan jumlah worker sesuai CPU yang tersedia.
- Parameter fungsi: path folder latih, path folder uji, transformasi (komposisi dari `transforms`), ukuran batch, dan jumlah worker.

Menjalankan sel ini menulis file `going_modular/data_setup.py` (muncul di panel berkas). Itulah skrip Python pertama kita, walau belum berisi isi fungsi. (Baris `%%writefile` harus
berada di baris pertama sel agar sel itu tidak dijalankan sebagai kode biasa.)

## Docstring fungsi

Contoh docstring dengan gaya Google. Untuk fungsi besar, tulis ringkasan, `Args`, `Returns`, dan contoh pemakaian:

```python
    """Membuat DataLoader latih dan uji.

    Mengambil path direktori latih dan uji, lalu mengubahnya menjadi
    Dataset PyTorch, lalu menjadi DataLoader PyTorch.

    Args:
      train_dir: Path ke direktori data latih.
      test_dir: Path ke direktori data uji.
      transform: Transformasi torchvision yang diterapkan pada data latih dan uji.
      batch_size: Jumlah sampel per batch pada tiap DataLoader.
      num_workers: Jumlah worker per DataLoader.

    Returns:
      Tuple (train_dataloader, test_dataloader, class_names).
      class_names adalah list kelas target.

    Example usage:
      train_dataloader, test_dataloader, class_names = create_dataloaders(
          train_dir=path/to/train_dir,
          test_dir=path/to/test_dir,
          transform=some_transform,
          batch_size=32,
          num_workers=4)
    """
```

Docstring penting bukan hanya untuk orang lain, melainkan juga untuk dirimu sendiri yang membuka kode ini beberapa bulan lagi. Kamu bebas menyesuaikan fungsi dan docstring dengan caramu;
ini hanya salah satu cara.

## Tantangan

Tulis isi fungsi: gabungkan kode pembuatan dataset (`ImageFolder`), pengambilan nama kelas, dan pembuatan DataLoader, lalu kembalikan `train_dataloader`, `test_dataloader`, dan `class_names`.
Kita kerjakan di sub-bab berikutnya.

## Ringkasan

- `%%writefile path/file.py` menulis isi sel ke file; baris itu harus paling atas di sel.
- Buat direktori target dengan `os.makedirs(..., exist_ok=True)`.
- Skrip perlu impor sendiri dan sebaiknya diawali docstring file serta docstring fungsi gaya Google.
