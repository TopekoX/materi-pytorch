# Gambaran Blok MLP

## Learning objectives

- Memahami isi MLP block: layer linear, GELU, dan dropout.

## Apa kata paper?

Section 3.1: MLP berisi **dua layer dengan non-linearitas GELU**. Residual connection dan LayerNorm mengikuti pola yang sama dengan MSA block.

!!! info "Banyak nama, satu benda"
    *Fully connected*, *dense*, *linear*, dan *feedforward* sering merujuk ke hal yang sama. PyTorch menyebutnya `nn.Linear`.

## Non-linearitas: GELU

Kalau hanya menumpuk layer linear, hasilnya tetap linear (garis lurus). **Fungsi aktivasi** non-linear membuat model bisa mempelajari pola yang rumit:
dengan kombinasi garis lurus dan tidak lurus, pola apa pun bisa digambar.

**GELU** (*Gaussian Error Linear Unit*) mirip **ReLU** yang sudah kita kenal, tetapi lebih halus:

- ReLU mengubah semua nilai negatif menjadi nol.
- GELU masih meloloskan sedikit nilai negatif, dengan lengkungan yang mulus.

![Perbandingan kurva ReLU dan GELU](../assets/images/gelu-relu.svg)

Di PyTorch: `nn.GELU()`.

## Dropout

Detail ini tidak ada di Section 3.1; ada di Appendix B: dropout, bila dipakai, dipasang **setelah setiap layer dense** (kecuali proyeksi qkv). Informasi di paper memang sering tersebar.

Jadi susunannya:

```python
# pseudocode
x = linear(x)
x = non_linear(x)   # GELU
x = dropout(x)
x = linear(x)
x = dropout(x)
```

## Latihan

Buat class `MLPBlock` yang berisi LayerNorm, MLP, dan dropout, lalu `forward`-nya.

## Ringkasan

- MLP block: LN, lalu Linear, GELU, Dropout, Linear, Dropout.
