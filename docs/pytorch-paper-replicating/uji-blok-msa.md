# Menguji Blok MSA

## Learning objectives

- Memeriksa bentuk input dan output blok MSA.

## Kenapa diuji sekarang?

Menguji tiap block segera setelah dibuat jauh lebih mudah daripada mencari kesalahan setelah semuanya dirakit.

```python
multihead_self_attention_block = MultiheadSelfAttentionBlock(embedding_dim=768,
                                                             num_heads=12)

patched_image_through_msa_block = multihead_self_attention_block(patch_and_position_embedding)
print(f"Input: {patch_and_position_embedding.shape}")
print(f"Output: {patched_image_through_msa_block.shape}")
```

```text title="Output"
Input: torch.Size([1, 197, 768])
Output: torch.Size([1, 197, 768])
```

`patch_and_position_embedding` adalah hasil persamaan 1.

## Bentuk sama, isi berbeda

Bentuknya tidak berubah, tetapi **nilainya berubah**. Kalau kedua tensor dicetak, angka-angkanya berbeda. Tiap vektor patch kini sudah dipengaruhi oleh patch lain lewat attention.

Saat ini bobot layer masih acak, jadi angkanya belum bermakna. Setelah training, dan setelah melewati banyak block encoder serta banyak contoh gambar, representasinya diharapkan menjadi bagus.

Bentuk yang tetap ini penting: itu yang membuat block bisa dijumlahkan dengan inputnya (residual connection) dan ditumpuk berkali-kali.

!!! tip "Error yang sering muncul"
    `cannot assign module before Module.__init__() call` artinya baris `super().__init__()` belum ditulis di `__init__`.

## Latihan

Lakukan hal yang sama untuk persamaan 3: buat MLP block.

## Ringkasan

- Blok MSA mempertahankan bentuk `[1, 197, 768]` dan mengubah isinya.
