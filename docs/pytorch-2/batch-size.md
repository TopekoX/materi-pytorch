# Batch dan Ukuran Gambar

## Learning objectives

- Mengecek memory GPU dari kode.
- Menentukan *batch size* dan ukuran gambar secara otomatis.

## Cek memory GPU

```python
# Memory GPU yang masih kosong dan total memory
total_free_gpu_memory, total_gpu_memory = torch.cuda.mem_get_info()
print(f"Total free GPU memory: {round(total_free_gpu_memory * 1e-9, 3)} GB")
print(f"Total GPU memory: {round(total_gpu_memory * 1e-9, 3)} GB")
```

`torch.cuda.mem_get_info()` mengembalikan dua angka dalam **byte**: memory yang masih bebas (belum dipakai proses lain) dan total memory.
Dikali `1e-9` supaya menjadi GB yang lebih mudah dibaca. Pada A100, memory bebasnya sekitar 40 GB.

## Atur otomatis

```python
# Tentukan batch size dan ukuran gambar sesuai memory GPU
total_free_gpu_memory_gb = round(total_free_gpu_memory * 1e-9, 3)
if total_free_gpu_memory_gb >= 16:
    BATCH_SIZE = 128 # boleh dicoba lebih besar
    IMAGE_SIZE = 224
else:
    BATCH_SIZE = 32
    IMAGE_SIZE = 128

print(f"GPU memory available is {total_free_gpu_memory_gb} GB, using batch size of {BATCH_SIZE} and image size {IMAGE_SIZE}")
```

| Memory bebas | Batch size | Ukuran gambar |
| --- | --- | --- |
| 16 GB ke atas | 128 | 224 |
| Kurang dari 16 GB | 32 | 128 |

Kalau *batch size* terlalu besar, muncul error **CUDA out of memory**, salah satu error paling sering di deep learning.
Angka 16, 128, dan 32 di atas berasal dari pengalaman memakai A100. Sesuaikan dengan GPU dan datamu sendiri.

## Sesuaikan transformasi

Kalau ukuran data berubah, transformasinya **juga harus diubah**:

```python
transforms.crop_size = IMAGE_SIZE
transforms.resize_size = IMAGE_SIZE
print(f"Updated data transforms:\n{transforms}")
```

Dengan `IMAGE_SIZE = 224`:

```text title="Output"
Updated data transforms:
ImageClassification(
    crop_size=224
    resize_size=224
    mean=[0.485, 0.456, 0.406]
    std=[0.229, 0.224, 0.225]
    interpolation=InterpolationMode.BILINEAR
)
```

`crop_size` memang sudah 224, jadi yang benar-benar berubah hanya `resize_size`, dari 232 menjadi 224.

## Ringkasan

- `torch.cuda.mem_get_info()` memberi memory bebas dan total.
- Pilih batch size dan ukuran gambar sesuai memory, lalu perbarui transformasinya.
