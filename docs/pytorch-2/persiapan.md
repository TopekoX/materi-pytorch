# Persiapan Colab

## Learning objectives

- Menyiapkan notebook dengan GPU.
- Memastikan PyTorch yang dipakai minimal versi 2.0.

## Notebook baru

Buat notebook baru di Google Colab, misalnya bernama *PyTorch 2 intro*. Lalu aktifkan GPU:

**Runtime → Change runtime type → Hardware accelerator → GPU**

Banyak speedup PyTorch 2.0 muncul di GPU yang lebih baru. Di sini dipakai **A100**, GPU kelas server yang tersedia lewat Colab Pro (kelas *premium*).

!!! note "Tidak punya A100?"
    Kode di bab ini tetap bisa dijalankan. Hanya saja speedup yang terlihat mungkin tidak sebesar di GPU yang lebih baru.

## Cek versi PyTorch

Kode berikut memeriksa versi PyTorch, dan meng-install versi 2.x kalau yang ada masih 1.x:

```python
import torch

# Cek versi PyTorch
pt_version = torch.__version__
print(f"[INFO] Current PyTorch version: {pt_version} (should be 2.x+)")

# Install PyTorch 2.0 kalau perlu
if pt_version.split(".")[0] == "1": # apakah versinya diawali angka 1?
    !pip3 install -U torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    print("[INFO] PyTorch 2.x installed, if you're on Google Colab, you may need to restart your runtime.")
    import torch
    pt_version = torch.__version__
    print(f"[INFO] Current PyTorch version: {pt_version} (should be 2.x+)")
else:
    print("[INFO] PyTorch 2.x installed, you'll be able to use the new features.")
```

Penjelasannya:

- `torch.__version__` adalah teks versi, misalnya berawalan `2.0`.
- `split(".")[0]` memotong teks di setiap titik lalu mengambil bagian pertama, yaitu angka versi utama.
- `!pip3 install` adalah perintah terminal yang dijalankan dari sel notebook. `-U` berarti *upgrade*.

Colab sekarang sudah membawa PyTorch 2.x, jadi biasanya bagian install tidak dijalankan. Kalau bekerja di komputer sendiri, mungkin PyTorch perlu di-upgrade dulu.

## Ringkasan

- Aktifkan GPU di Colab.
- Pastikan versi PyTorch 2.0 atau lebih baru.
