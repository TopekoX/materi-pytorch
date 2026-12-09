# Pengenalan PyTorch

<p align="center" markdown>
  ![Logo PyTorch](assets/images/pytorch-logo.png){ width=320 }
</p>

Selamat datang di **Belajar PyTorch**, catatan dan materi belajar PyTorch dari dasar.
Halaman ini adalah pengantar: apa itu PyTorch, kenapa banyak dipakai, dan apa saja yang akan dipelajari.

## Apa itu PyTorch?

[PyTorch](https://pytorch.org/) adalah library open source untuk *machine learning* dan *deep learning*,
awalnya dikembangkan oleh Meta AI dan sekarang berada di bawah PyTorch Foundation (Linux Foundation).
PyTorch dipakai luas di dunia riset maupun industri, mulai dari computer vision, NLP, hingga model bahasa besar (LLM).

## Kenapa PyTorch?

- **Pythonic**: API terasa seperti Python/NumPy biasa, mudah dibaca dan di-debug.
- **Dynamic computation graph**: graf komputasi dibangun saat kode dijalankan (*define-by-run*), sehingga fleksibel.
- **Autograd**: turunan (gradien) dihitung otomatis, dasar dari proses *training*.
- **Dukungan GPU**: tensor bisa dipindah ke GPU (CUDA, dan backend lain) dengan satu baris kode.
- **Ekosistem luas**: `torchvision`, `torchaudio`, `torchtext`, serta banyak library pendukung lainnya.

## Konsep inti

| Konsep | Fungsi |
| --- | --- |
| `Tensor` | Array multidimensi, struktur data utama di PyTorch |
| `autograd` | Menghitung gradien secara otomatis |
| `torch.nn` | Blok penyusun jaringan saraf (layer, loss, dll.) |
| `torch.optim` | Optimizer untuk memperbarui parameter model |
| `Dataset` / `DataLoader` | Memuat dan mengelompokkan data (*batching*) |

## Contoh singkat

```python
import torch

x = torch.tensor([2.0, 3.0], requires_grad=True)
y = (x ** 2).sum()   # y = x1^2 + x2^2
y.backward()         # hitung dy/dx secara otomatis

print(x.grad)        # tensor([4., 6.])
```

## Alur kerja *training* secara umum

```mermaid
flowchart LR
    A[Data] --> B[Model]
    B --> C[Loss]
    C --> D[Backward]
    D --> E[Optimizer step]
    E --> B
```

## Mulai dari mana?

<div class="grid cards" markdown>

- :material-rocket-launch: **[Prasyarat](getting-started/index.md)**

    Pengetahuan dan perangkat yang perlu disiapkan.

- :material-school: **[PyTorch Fundamental](pytorch-fundamental/index.md)**

    Materi dasar PyTorch.

</div>
