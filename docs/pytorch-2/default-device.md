# Default Device

## Learning objectives

- Mengatur device dengan *context manager*.
- Mengatur device secara global.

## Cara lama

Selama ini tensor dan model dipindahkan satu per satu dengan `.to(device)`. Lama-lama melelahkan. PyTorch 2.0 menambahkan dua cara baru.

!!! note "Butuh PyTorch 2.x"
    Kedua cara di bawah akan error pada PyTorch di bawah 2.0.

## Cara 1: context manager

**Context manager** adalah blok `with` di Python: pengaturannya hanya berlaku di dalam blok itu.

```python
import torch

# Tentukan device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Semua tensor yang dibuat di dalam blok ini berada di device tersebut
with torch.device(device):
    layer = torch.nn.Linear(20, 30)
    print(f"Layer weights are on device: {layer.weight.device}")
    print(f"Layer creating data on device: {layer(torch.randn(128, 20)).device}")
```

Di mesin dengan GPU:

```text title="Output"
Layer weights are on device: cuda:0
Layer creating data on device: cuda:0
```

Tidak ada `.to(device)`, tetapi bobot layer dan data sudah berada di GPU. `cuda:0` berarti GPU pertama (nomor mulai dari 0).

## Cara 2: secara global

Kalau ingin berlaku di seluruh skrip atau notebook, atur sekali di bagian atas:

```python
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

# Atur device bawaan
torch.set_default_device(device)

# Tensor yang dibuat tanpa menyebut device akan berada di device bawaan
layer = torch.nn.Linear(20, 30)
print(f"Layer weights are on device: {layer.weight.device}")
print(f"Layer creating data on device: {layer(torch.randn(128, 20)).device}")
```

```text title="Output"
Layer weights are on device: cuda:0
Layer creating data on device: cuda:0
```

## Kembali ke CPU

```python
torch.set_default_device("cpu")

layer = torch.nn.Linear(20, 30)
print(f"Layer weights are on device: {layer.weight.device}")
print(f"Layer creating data on device: {layer(torch.randn(128, 20)).device}")
```

```text title="Output"
Layer weights are on device: cpu
Layer creating data on device: cpu
```

Di sisa bab ini kita tetap memakai `.to(device)` seperti biasa, tetapi sekarang kamu tahu ada pilihan lain.

## Ringkasan

- `with torch.device(device):` mengatur device untuk satu blok.
- `torch.set_default_device(device)` mengatur device untuk seluruh program.
