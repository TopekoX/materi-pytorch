# Encoder Bawaan PyTorch

## Learning objectives

- Membuat encoder yang setara dengan `nn.TransformerEncoderLayer`.
- Memahami kapan membuat sendiri dan kapan memakai bawaan.

## Layer siap pakai

Karena arsitektur Transformer sangat populer, PyTorch sudah menyediakannya (berdasarkan *Attention is All You Need*):

```python
torch_transformer_encoder_layer = nn.TransformerEncoderLayer(
    d_model=768,            # D (Table 1)
    nhead=12,               # Heads (Table 1)
    dim_feedforward=3072,   # MLP size (Table 1)
    dropout=0.1,            # Table 3
    activation="gelu",
    batch_first=True,       # dimensi batch di depan
    norm_first=True)        # LayerNorm sebelum attention dan MLP
torch_transformer_encoder_layer
```

Nama argumennya berbeda dari milik kita, tetapi artinya sama: `d_model` = embedding dimension, `nhead` = jumlah head, `dim_feedforward` = MLP size.

**`norm_first=True` penting.** Bawaannya `False`: normalisasi dilakukan **sesudah** attention dan MLP, seperti pada Transformer asli. ViT melakukannya **sebelum**, jadi harus diubah.

## Bandingkan

```python
summary(model=torch_transformer_encoder_layer,
        input_size=(1, 197, 768),
        col_names=["input_size", "output_size", "num_params", "trainable"],
        col_width=20,
        row_settings=["var_names"])
```

Susunan barisnya terlihat sedikit berbeda, tetapi jumlah parameternya **7.087.872**, sama persis dengan buatan kita.

## Menumpuk banyak layer

Ada juga `nn.TransformerEncoder`, yang menerima sebuah encoder layer dan `num_layers` (12 untuk ViT-Base).

## Lalu kenapa tadi dibuat sendiri?

Untuk **berlatih**. Sekarang kita tahu apa yang terjadi di dalamnya. Kalau paper lain memakai variasi sedikit berbeda, kita tahu bagian mana yang harus diubah.

## Keuntungan memakai bawaan

- **Lebih kecil peluang salah.** Layer di PyTorch sudah melalui banyak pengujian. Buatan sendiri bisa tampak berjalan padahal keliru.
- **Bisa lebih cepat.** Sejak PyTorch 1.12 ada jalur cepat (*BetterTransformer*) untuk inferensi bila syarat tertentu di dokumentasi terpenuhi, dengan percepatan bisa lebih dari 2 kali pada banyak kasus.

!!! info "Istilah: inferensi"
    **Inferensi** adalah memakai model yang sudah dilatih untuk membuat prediksi.

## Ringkasan

- `nn.TransformerEncoderLayer` dengan `norm_first=True` dan GELU setara dengan block buatan kita.
