# Tensor di GPU

## Learning objectives

- Memindahkan tensor ke device target dengan `.to(device)`.
- Memindahkan tensor kembali ke CPU dengan `.cpu()` agar bisa dipakai NumPy.

Tensor dan model dipindahkan ke GPU karena GPU unggul dalam perhitungan numerik, dan perhitungan kita adalah
operasi tensor. Jika komputasi lebih cepat, pola pada data lebih cepat ditemukan, lebih banyak eksperimen bisa
dilakukan, dan model terbaik lebih cepat dicapai.

## Tensor di CPU (bawaan)

```python
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

tensor = torch.tensor([1, 2, 3], device="cpu")
print(tensor, tensor.device)
```

```text title="Output"
tensor([1, 2, 3]) cpu
```

Tanpa parameter `device`, tensor tetap berada di CPU secara default.

## Memindahkan ke device target

```python
tensor_on_gpu = tensor.to(device)
tensor_on_gpu
```

Jika GPU tersedia:

```
tensor([1, 2, 3], device='cuda:0')
```

`cuda:0` adalah indeks GPU yang dipakai. Karena kita hanya punya satu GPU, indeksnya 0. Pada eksperimen
besar dengan banyak GPU, tensor bisa berada di GPU yang berbeda.

Berkat device agnostic code, kode ini tidak error walau tidak ada GPU: tensor pindah ke device target apa pun
yang tersedia (CPU saja atau GPU). Method `.to()` juga dipakai untuk model nanti.

## Memindahkan kembali ke CPU

NumPy hanya bekerja dengan CPU. Tensor di GPU tidak bisa langsung diubah menjadi array NumPy:

```python
tensor_on_gpu.numpy()
```

```text title="Output"
TypeError: can't convert cuda:0 device type tensor to numpy. Use Tensor.cpu() to copy the tensor to host memory first.
```

Ini contoh ketiga dari tiga error terbesar di PyTorch (setelah shape dan tipe data): **device salah**.
Pesan error PyTorch sangat membantu, dan solusinya sudah disebutkan di sana: panggil `.cpu()` dulu.

```python
tensor_back_on_cpu = tensor_on_gpu.cpu().numpy()
tensor_back_on_cpu
```

```text title="Output"
array([1, 2, 3])
```

`tensor_on_gpu` tetap tidak berubah karena hasilnya disimpan ke variabel lain:

```python
tensor_on_gpu
```

```text title="Output"
tensor([1, 2, 3], device='cuda:0')
```

## Latihan

- Aktifkan GPU di Colab dan cek ketersediaannya.
- Siapkan device agnostic code, buat beberapa tensor, dan pindahkan ke device yang berbeda.
- Coba menghitung dengan NumPy pada tensor di GPU untuk memunculkan error, lalu pindahkan kembali dan coba lagi.

## Ringkasan

- `tensor.to(device)` memindahkan tensor (dan nanti model) ke device target.
- NumPy hanya bekerja di CPU: gunakan `tensor.cpu().numpy()`.
- Tiga error umum: shape, tipe data, dan device.
- Multi-GPU memang didukung PyTorch, tetapi materi ini memakai satu GPU.
