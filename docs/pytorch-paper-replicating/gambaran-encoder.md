# Gambaran Transformer Encoder

## Learning objectives

- Memahami susunan Transformer encoder.
- Mengenal istilah encoder, decoder, dan residual connection.

## Menyatukan dua block

**Transformer encoder** adalah gabungan MSA block dan MLP block secara berselang-seling, masing-masing dengan residual connection.

![Transformer encoder: MSA block dan MLP block, masing-masing dengan residual connection](../assets/images/vit-encoder-block.svg)

## Kenapa disebut encoder?

- **Encoder** mengubah sebuah urutan menjadi **representasi yang bisa dipelajari**.
- **Decoder** mengubah representasi itu kembali menjadi **urutan lain**.

Contohnya penerjemahan: encoder mengubah kalimat bahasa Inggris menjadi angka, lalu decoder menyusun angka itu menjadi kalimat bahasa Jepang. Ini disebut *sequence to sequence* (seq2seq).
Istilahnya berasal dari Transformer asli yang dibuat untuk teks.

ViT tidak membutuhkan decoder, karena yang diinginkan hanya satu nama kelas, bukan urutan baru. Kalau mau, MLP head bisa dianggap "decoder"-nya, walau paper tidak menyebutnya begitu.

## Residual connection

Input sebuah block **ditambahkan** ke outputnya. Ini memungkinkan jaringan yang lebih dalam dilatih, dan mencegah nilai serta pembaruan bobot menjadi terlalu kecil.

## Pseudocode

```python
# pseudocode
x = msa_block(x_input) + x_input   # persamaan 2
x = mlp_block(x) + x               # persamaan 3
```

Di baris kedua, `x` di sebelah kanan adalah hasil baris pertama.

## Latihan

Buat class `TransformerEncoderBlock` memakai `MultiheadSelfAttentionBlock` dan `MLPBlock`, lengkap dengan residual connection.

## Ringkasan

- Encoder = MSA block + MLP block + dua residual connection.
