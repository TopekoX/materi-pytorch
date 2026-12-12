# Patch Embedding dengan Conv2d

## Learning objectives

- Membuat patch dan embedding sekaligus dengan `nn.Conv2d`.

## Mengingat konvolusi

Di bab Computer Vision (lewat situs CNN Explainer) kita melihat **kernel**, sebuah jendela kecil, bergeser di atas gambar dan menghasilkan angka di tiap posisi. Dua pengaturan pentingnya:

- **kernel_size**: ukuran jendela.
- **stride**: jarak geser jendela.

Kalau keduanya **sama dengan ukuran patch** (16), jendela mendarat tepat di satu patch, lalu melompat ke patch berikutnya tanpa tumpang tindih. Jadi satu operasi konvolusi sekaligus **memotong** gambar dan
**membuat embedding** tiap patch.

![Conv2d membuat feature map, lalu Flatten dan permute mengubahnya menjadi urutan embedding](../assets/images/vit-patch-embedding.svg)

Gagasan ini juga ada di paper, Section 3.1 bagian *Hybrid Architecture*: urutan input bisa dibentuk dari **feature map** sebuah CNN, lalu dimensi spasialnya diratakan.

## Kodenya

```python
patch_size = 16

conv2d = nn.Conv2d(in_channels=3,        # gambar berwarna
                   out_channels=768,     # D dari Table 1
                   kernel_size=patch_size,
                   stride=patch_size,
                   padding=0)
```

| Argumen | Nilai | Alasan |
|---|---|---|
| `in_channels` | 3 | Gambar RGB punya 3 kanal |
| `out_channels` | 768 | Tiap patch ingin diwakili 768 angka |
| `kernel_size` | 16 | Seukuran satu patch |
| `stride` | 16 | Melompat tepat satu patch |
| `padding` | 0 | Tidak perlu tambahan tepi |

Untuk model yang lebih besar, cukup ganti `out_channels`.

```python
image_out_of_conv = conv2d(image.unsqueeze(0))   # tambah dimensi batch
print(image_out_of_conv.shape)
```

```text title="Output"
torch.Size([1, 768, 14, 14])
```

`unsqueeze(0)` menambah dimensi di depan: `[3, 224, 224]` menjadi `[1, 3, 224, 224]`, karena layer mengharapkan **batch** gambar.

Cara membaca outputnya: 1 gambar, **768 feature map**, masing-masing berukuran 14 x 14. Ingat 14 x 14 = **196**, jumlah patch. Tiap patch kini diwakili 768 angka, satu dari tiap feature map.

## Latihan

Ratakan dua dimensi terakhir (14 dan 14) menjadi satu dengan `nn.Flatten`.

## Ringkasan

- `Conv2d` dengan kernel = stride = patch size memotong dan meng-embed dalam satu langkah.
