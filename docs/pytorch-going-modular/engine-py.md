# Membuat engine.py

## Learning objectives

- Memindahkan `train_step`, `test_step`, dan `train` ke skrip `engine.py`.
- Mengenal type annotation sebagai petunjuk tipe.
- Memastikan semua impor tersedia di dalam skrip.

Kita pindahkan fungsi training dan testing agar tidak perlu menulis ulang loop-nya. Menulisnya memang menyenangkan, tetapi kita sudah cukup berlatih. Fungsi-fungsinya sama dengan di bab
sebelumnya; yang ditambahkan hanya docstring gaya Google.

## Type annotation

Kamu akan melihat anotasi seperti ini:

```python
def train_step(model: torch.nn.Module, ...) -> Tuple[float, float]:
```

Ini **type annotation** Python: petunjuk bagi pembaca kode (termasuk dirimu nanti) tentang tipe argumen dan tipe nilai kembaliannya. Di sini `model` bertipe `torch.nn.Module` dan fungsi mengembalikan
tuple berisi dua `float`. Itu hanya petunjuk dan tidak dipaksakan oleh Python.

## Isi skrip

```python
%%writefile going_modular/engine.py
"""
Berisi fungsi untuk melatih dan menguji model PyTorch.
"""
from typing import Dict, List, Tuple

import torch
from tqdm.auto import tqdm

def train_step(...):
    ...   # sama seperti sebelumnya, dengan docstring

def test_step(...):
    ...

def train(...):
    ...   # memanggil train_step dan test_step, mengembalikan dictionary hasil
```

Isi tiga fungsi disalin dari sel notebook yang sudah diuji. Hal yang perlu diingat:

- Kita harus mengimpor semua modul yang dibutuhkan fungsi-fungsi itu: `Dict`, `List`, `Tuple` dari `typing` (untuk type annotation), `torch`, dan `tqdm` untuk progress bar. Tanpa impor,
  fungsi akan error.
- Ini skrip paling panjang, tetapi fungsionalitasnya cukup banyak, jadi pantas disimpan sekali dan dipakai berkali-kali.

Setelah sel dijalankan, file `going_modular/engine.py` muncul.

## Memeriksa impor

```python
from going_modular import engine
engine.train
```

Memanggil `engine.train()` tanpa argumen menghasilkan error bahwa argumen wajib hilang: `model`, `train_dataloader`, `test_dataloader`, `optimizer`, `loss_fn`, `epochs`, dan `device`.
Artinya fungsi sudah dapat diakses. Kita akan memakainya sungguhan nanti.

## Latihan kecil

Berikutnya adalah fungsi penyimpanan model. Cobalah mengubah fungsi `save_model` menjadi skrip `utils.py` (singkatan dari *utilities*) sendiri sebelum membaca sub-bab berikutnya.

## Ringkasan

- `engine.py` memuat `train_step`, `test_step`, dan `train`.
- Impor yang diperlukan (`typing`, `torch`, `tqdm`) harus ditulis di dalam skrip.
- Type annotation hanya petunjuk tipe untuk pembaca kode.
