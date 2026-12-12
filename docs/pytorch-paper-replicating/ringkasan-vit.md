# Ringkasan Model ViT

## Learning objectives

- Menguji ViT buatan sendiri dan membaca ringkasannya.

## Uji forward pass

Sebelum training, lewatkan satu tensor acak seukuran gambar untuk memastikan tidak ada error:

```python
set_seeds()

random_image_tensor = torch.randn(1, 3, 224, 224)

vit = ViT(num_classes=len(class_names))
vit(random_image_tensor).shape
```

```text title="Output"
torch.Size([1, 3])
```

Keluarannya tiga **logit**, satu per kelas. Logit adalah skor mentah sebelum diubah menjadi probabilitas. Dengan `num_classes` bawaan, keluarannya 1000.
Nilainya belum bermakna karena bobot dan inputnya acak.

## Ringkasan dengan torchinfo

```python
summary(model=vit,
        input_size=(32, 3, 224, 224),
        col_names=["input_size", "output_size", "num_params", "trainable"],
        col_width=20,
        row_settings=["var_names"])
```

Kita bisa melihat alur lengkapnya: patch embedding, dropout, 12 block encoder (masing-masing MSA dan MLP), lalu classifier.

## Dari mana 85 juta parameter?

| Bagian | Parameter |
|---|---|
| Patch embedding | 590.592 |
| Class token | 768 |
| Position embedding (197 x 768) | 151.296 |
| 12 block encoder (12 x 7.087.872) | 85.054.464 |
| Classifier (3 kelas) | 3.843 |
| **Total** | **85.800.963** |

Hampir seluruhnya ada di encoder. Ini model terbesar yang kita buat sejauh ini.

Kita memulai dari pertanyaan "apa itu replikasi paper", dan sekarang gambar, rumus, serta teks paper sudah menjadi kode PyTorch.

## Latihan

Buat loss function dan optimizer, lalu latih model ini pada data pizza, steak, dan sushi.

## Ringkasan

- ViT-Base untuk 3 kelas memiliki 85.800.963 parameter.
