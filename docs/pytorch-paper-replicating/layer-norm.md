# Layer Normalization

## Learning objectives

- Memahami apa yang dilakukan LayerNorm dan kenapa berguna.

## Apa itu normalisasi?

**Normalisasi** membuat sekumpulan angka punya **rata-rata** dan **standar deviasi** (ukuran sebaran) yang seragam. Tanpa itu, satu vektor bisa berisi angka ribuan sementara yang lain pecahan kecil.

## LayerNorm

[`torch.nn.LayerNorm`](https://pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html) menghitung rata-rata dan standar deviasi pada dimensi terakhir sebesar `normalized_shape`.
Pada ViT, itu **dimensi embedding** (768). Artinya tiap vektor token dinormalisasi sendiri-sendiri.

```python
layer_norm = nn.LayerNorm(normalized_shape=768)
layer_norm(torch.randn(1, 197, 768)).shape
```

```text title="Output"
torch.Size([1, 197, 768])
```

Bentuk tidak berubah; hanya sebaran nilainya.

## Analogi tangga

Bayangkan menuruni tangga yang tiap anak tangganya berbeda tinggi, lebar, dan bentuk. Kamu harus melangkah hati-hati. Kalau semua anak tangga seragam, kamu bisa turun cepat tanpa banyak berpikir.

Training dengan *gradient descent* juga sedang "menuruni" kurva loss. Normalisasi membuat anak tangganya seragam, sehingga:

- training bisa **lebih cepat**;
- gradien lebih **mulus**;
- **generalisasi** (kemampuan pada data baru) lebih baik.

## Latihan

Buat class `MultiheadSelfAttentionBlock`. Di `__init__` siapkan `LayerNorm` dan `MultiheadAttention`; di `forward`, lewatkan data ke normalisasi dulu, baru ke attention.

## Ringkasan

- LayerNorm menyeragamkan rata-rata dan sebaran tiap vektor embedding.
- Manfaatnya training lebih cepat dan stabil.
