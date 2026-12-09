# Prasyarat

Sebelum mulai belajar PyTorch, pastikan hal-hal berikut sudah siap.

## Pengetahuan dasar

- **Python**: fungsi, class, list/dict, *list comprehension*, dan dasar OOP.
- **NumPy**: membuat dan memanipulasi array, *indexing*, *slicing*, *broadcasting*.
- **Matematika dasar**:
    - Aljabar linear: vektor, matriks, perkalian matriks.
    - Kalkulus: turunan dan *chain rule* (dasar dari *backpropagation*).
    - Probabilitas dan statistika dasar: rata-rata, varians, distribusi.
- **Konsep machine learning** (membantu, tidak wajib): data latih/uji, *overfitting*, *loss function*.

!!! tip "Belum menguasai semuanya?"
    Tidak masalah. Konsep matematika akan diperkenalkan seperlunya saat dibutuhkan.

## Perangkat

| Kebutuhan | Keterangan |
| --- | --- |
| Python | Versi 3.9 atau lebih baru (cek versi yang didukung di [pytorch.org](https://pytorch.org/get-started/locally/)) |
| `pip` / `venv` | Untuk membuat lingkungan terisolasi |
| Editor | VS Code, PyCharm, atau Jupyter Notebook |
| GPU (opsional) | GPU NVIDIA dengan CUDA mempercepat training, tetapi CPU sudah cukup untuk materi awal |

## Menyiapkan lingkungan

Pilih salah satu: `venv` (bawaan Python) atau Conda.

=== "venv (Windows)"

    ```powershell
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install torch
    ```

=== "venv (macOS / Linux)"

    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    pip install torch
    ```

=== "Conda"

    Install [Miniconda](https://docs.conda.io/en/latest/miniconda.html) atau Anaconda terlebih dahulu, lalu:

    ```bash
    conda create -n belajar-pytorch python=3.11
    conda activate belajar-pytorch
    pip install torch
    ```

    Untuk keluar dari environment: `conda deactivate`.

!!! note "Varian GPU"
    Untuk versi CUDA tertentu, gunakan perintah instalasi dari
    [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/).

## Verifikasi instalasi

```python
import torch

print(torch.__version__)
print(torch.rand(2, 3))
print("CUDA tersedia:", torch.cuda.is_available())
```

Jika tidak ada error dan tensor tercetak, lingkungan sudah siap.

## Ringkasan

- Kuasai dasar Python, NumPy, dan matematika.
- Siapkan Python dan virtual environment.
- Install PyTorch dan verifikasi dengan `import torch`.
