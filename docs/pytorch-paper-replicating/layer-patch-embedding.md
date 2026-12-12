# Layer PatchEmbedding

## Learning objectives

- Membuat modul `PatchEmbedding` sendiri.

> Pembuatan deep neural network dimulai dari layer pertama.

## Rencana

1. Buat class turunan `nn.Module`.
2. Inisialisasi dengan `in_channels`, `patch_size`, dan `embedding_dim`.
3. Buat layer `Conv2d` untuk mengubah gambar menjadi patch.
4. Buat layer `Flatten` untuk meratakan feature map.
5. Tulis metode `forward`.
6. Pastikan urutan dimensi outputnya benar.

## Kodenya

```python
class PatchEmbedding(nn.Module):
    """Mengubah gambar 2D menjadi urutan embedding 1D yang bisa dipelajari."""
    def __init__(self,
                 in_channels: int = 3,
                 patch_size: int = 16,
                 embedding_dim: int = 768):
        super().__init__()
        self.patch_size = patch_size

        self.patcher = nn.Conv2d(in_channels=in_channels,
                                 out_channels=embedding_dim,
                                 kernel_size=patch_size,
                                 stride=patch_size,
                                 padding=0)

        self.flatten = nn.Flatten(start_dim=2, end_dim=3)

    def forward(self, x):
        image_resolution = x.shape[-1]
        assert image_resolution % self.patch_size == 0, f"Input image size must be divisible by patch size, image shape: {image_resolution}, patch size: {self.patch_size}"

        x_patched = self.patcher(x)
        x_flattened = self.flatten(x_patched)

        # [batch, D, N] -> [batch, N, D]
        return x_flattened.permute(0, 2, 1)
```

Untuk yang belum terbiasa dengan class:

- `nn.Module` adalah kelas dasar semua layer dan model di PyTorch.
- `__init__` dijalankan sekali saat objek dibuat; di sini layer disiapkan.
- `super().__init__()` menyiapkan bagian warisan dari `nn.Module`. Wajib ada.
- `self.` menyimpan sesuatu di objek agar bisa dipakai di metode lain.
- `forward` menentukan apa yang terjadi saat data dilewatkan.
- `int = 16` berarti tipenya integer dengan nilai bawaan 16.
- `x.shape[-1]` mengambil ukuran dimensi terakhir, yaitu lebar gambar.

Nilai bawaannya mengikuti ViT-Base, tetapi bisa diganti saat membuat objek.

## Mencobanya

```python
set_seeds()

patchify = PatchEmbedding(in_channels=3, patch_size=16, embedding_dim=768)

print(f"Input: {image.unsqueeze(0).shape}")
patch_embedded_image = patchify(image.unsqueeze(0))
print(f"Output: {patch_embedded_image.shape}")
```

```text title="Output"
Input: torch.Size([1, 3, 224, 224])
Output: torch.Size([1, 196, 768])
```

`set_seeds()` dipanggil karena layer baru diisi bobot acak; dengan seed, hasilnya lebih konsisten. Output ini sama persis dengan yang kita hitung dengan tangan.

## Menguji assert

Gambar 250 x 250 tidak habis dibagi 16, sehingga harus ditolak:

```python
patchify(torch.randn(1, 3, 250, 250))   # AssertionError
```

Pesan error yang jelas jauh lebih membantu daripada hasil yang diam-diam salah.

!!! tip
    Jangan lupa `self.patch_size = patch_size` di `__init__`. Tanpa baris itu, muncul error bahwa objek tidak punya atribut `patch_size`.

## Ringkasan

- `PatchEmbedding` = `Conv2d` + `Flatten` + `permute`.
- Assert menjaga ukuran gambar cocok dengan ukuran patch.
