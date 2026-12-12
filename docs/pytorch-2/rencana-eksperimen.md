# Rencana Eksperimen

## Learning objectives

- Memahami empat eksperimen yang akan dijalankan.

## Yang diukur: kecepatan

Semua eksperimen memakai model dan data yang sama. Kita **tidak** mengejar akurasi, karena yang dijanjikan `torch.compile()` adalah **kecepatan**.

| Eksperimen | Jenis | Model | Data | Epoch | Batch size | Ukuran gambar | `torch.compile()` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Single run | ResNet50 | CIFAR10 | 5 | 128 | 224 | Tidak |
| 2 | Single run | ResNet50 | CIFAR10 | 5 | 128 | 224 | Ya |
| 3 | Multi run | ResNet50 | CIFAR10 | 3 x 5 | 128 | 224 | Tidak |
| 4 | Multi run | ResNet50 | CIFAR10 | 3 x 5 | 128 | 224 | Ya |

- **Single run:** dijalankan sekali.
- **Multi run:** dijalankan tiga kali lalu dirata-rata, supaya hasil sekali jalan bukan cuma kebetulan.

ResNet50 dan CIFAR10 dipilih karena mudah didapat dari torchvision. Kalau PyTorch 2.0 tidak membantu pada percobaan sederhana, sulit berharap ia membantu pada percobaan rumit.

!!! warning "Sesuaikan dengan GPU-mu"
    *Batch size* 128 dan gambar 224 x 224 dipilih untuk A100 yang punya memory sekitar 40 GB. Kalau memory GPU-mu lebih kecil, keduanya mungkin perlu diturunkan.
    Memory GPU bisa dilihat dengan `nvidia-smi`.

## Import yang dipakai

```python
import torch
import torchvision

print(f"PyTorch version: {torch.__version__}")
print(f"TorchVision version: {torchvision.__version__}")

# Tentukan device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
```

Nomor versi yang tercetak bergantung pada lingkunganmu.

## Ringkasan

- Empat eksperimen: single dan multi run, masing-masing dengan dan tanpa compile.
