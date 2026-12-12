# Membedah Persamaan 4

## Learning objectives

- Memahami bagaimana output klasifikasi dibuat.

## Rumusnya

$$\mathbf{y} = \text{LN}(\mathbf{z}^0_L) \quad (4)$$

- \(L\) (huruf besar) menunjuk **layer terakhir**.
- Angka \(0\) di atas menunjuk **token ke-0**, yaitu class token.

Jadi dari 197 vektor yang keluar dari encoder, **hanya class token** yang diambil, dinormalisasi, dan menjadi representasi gambar \(\mathbf{y}\).

## Kenapa cukup satu token?

Idenya meniru **BERT**, salah satu arsitektur Transformer untuk teks. Selama melewati self-attention, class token "memperhatikan" semua patch, sehingga ia bisa mengumpulkan informasi dari seluruh gambar.

## Classification head

Menurut paper, *classification head* (bagian penentu kelas) dipasang pada \(\mathbf{z}^0_L\):

- saat **pre-training**: MLP dengan satu hidden layer;
- saat **fine-tuning**: satu layer linear.

!!! info "Istilah: pre-training dan fine-tuning"
    **Pre-training** adalah melatih model pada dataset besar. **Fine-tuning** adalah melatih lanjutan model itu agar cocok dengan tugas yang lebih khusus.

Persamaan 4 hanya menuliskan LN, padahal gambar menyebut MLP head, sehingga bisa membingungkan. Penafsiran yang kita pakai: LN itu bagian dari MLP head. Kalau membaca paper, ambiguitas seperti ini wajar.

```python
# pseudocode
y_output = Linear_layer(LN_layer(x_output_mlp_block[0]))   # token ke-0
```

Keempat persamaan sekarang sudah ada dalam bentuk pseudocode. Langkah berikutnya mengubahnya menjadi layer PyTorch.

## Ringkasan

- Output dihitung dari class token saja.
- Head yang kita pakai: LayerNorm lalu satu layer linear.
