# Informasi GPU

## Learning objectives

- Memahami *compute capability score*.
- Mengecek informasi GPU dari kode.

## Kenapa perlu tahu GPU-nya?

Fitur kecepatan PyTorch 2.0 memanfaatkan perangkat keras pada GPU NVIDIA yang **lebih baru**. Ukuran "baru" ini dilihat dari **compute capability score**
(skor kemampuan komputasi) yang daftarnya ada di halaman developer NVIDIA. Cari saja *NVIDIA GPU compute capability*.

GPU dengan skor **8.0 ke atas** bisa memanfaatkan sebagian besar fitur baru. GPU di bawah 8.0 **tetap bisa memakai PyTorch 2.0**, tetapi speedup-nya mungkin tidak terlalu terasa.

| GPU NVIDIA | Skor | Kelas |
| --- | --- | --- |
| H100 | 9.0 | Data center |
| RTX 4090, RTX 4080 | 8.9 | Desktop |
| L4 | 8.9 | Data center |
| RTX 3090, RTX 3080 | 8.6 | Desktop |
| A100 | 8.0 | Data center |
| Titan RTX, T4 | 7.5 | Desktop / data center |
| V100 | 7.0 | Data center |

## Desktop dan data center

- **Desktop class:** GPU yang dipasang di komputer pribadi.
- **Data center class:** GPU di gudang komputer penyedia cloud, misalnya Google Cloud, Amazon Web Services, atau Lambda.

Speedup di GPU data center biasanya lebih besar daripada di desktop. Contohnya, RTX 3090 dan A100 sama-sama berarsitektur **Ampere**,
tetapi kemampuan perangkat kerasnya berbeda.

## Mengecek dari kode

```python
import torch

# Pastikan ada GPU NVIDIA
if torch.cuda.is_available():
    gpu_info = !nvidia-smi
    gpu_info = '\n'.join(gpu_info)
    if gpu_info.find("failed") >= 0:
        print("Not connected to a GPU, to leverage the best of PyTorch 2.0, you should connect to a GPU.")

    # Ambil nama GPU
    gpu_name = !nvidia-smi --query-gpu=gpu_name --format=csv
    gpu_name = gpu_name[1]
    GPU_NAME = gpu_name.replace(" ", "_") # ganti spasi dengan _ supaya enak dipakai di nama file
    print(f'GPU name: {GPU_NAME}')

    # Ambil skor kemampuan GPU
    GPU_SCORE = torch.cuda.get_device_capability()
    print(f"GPU capability score: {GPU_SCORE}")
    if GPU_SCORE >= (8, 0):
        print(f"GPU score higher than or equal to (8, 0), PyTorch 2.x speedup features available.")
    else:
        print(f"GPU score lower than (8, 0), PyTorch 2.x speedup features will be limited.")

    print(f"GPU information:\n{gpu_info}")

else:
    print("PyTorch couldn't find a GPU, to leverage the best of PyTorch 2.0, you should connect to a GPU.")
```

Penjelasannya:

- `nvidia-smi` adalah alat bawaan NVIDIA untuk melihat informasi GPU. Tanda `!` menjalankannya dari notebook.
- `torch.cuda.get_device_capability()` mengembalikan **tuple** `(major, minor)`, misalnya `(8, 0)` untuk A100.
- `GPU_SCORE >= (8, 0)` membandingkan dua tuple: angka major dulu, baru minor.
- `GPU_NAME` dan `GPU_SCORE` akan dipakai lagi nanti.

Isi keluarannya bergantung pada GPU yang kamu dapat.

!!! tip "Memilih GPU sendiri"
    Kalau ingin merakit komputer untuk deep learning, baca tulisan Tim Dettmers, *Which GPU for Deep Learning*, yang membandingkan performa dan biaya.

## Ringkasan

- Skor 8.0 ke atas berarti GPU siap memakai fitur kecepatan baru.
- `torch.cuda.get_device_capability()` memberi skor GPU.
