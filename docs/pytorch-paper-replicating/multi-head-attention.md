# Multi-Head Self-Attention

## Learning objectives

- Memahami gagasan self-attention.
- Mengenal query, key, value, dan "multi-head".

## Di mana posisi kita

Persamaan 1 sudah jadi. Sekarang Transformer encoder, yang punya dua block: **MSA block** (persamaan 2) dan **MLP block** (persamaan 3). Kita mulai dari MSA, singkatan *multi-head self-attention*.

## Self-attention dengan contoh kalimat

Perhatikan kalimat: *the animal didn't cross the street because it was too tired*. Kata **it** merujuk ke apa? Kita langsung tahu: **animal**, bukan street.

**Self-attention** adalah cara model menjawab pertanyaan seperti itu: untuk setiap elemen dalam urutan, **elemen mana dari urutan yang sama yang paling perlu diperhatikan?**
Disebut *self* karena urutan itu memperhatikan dirinya sendiri.

Pada ViT, elemennya adalah **patch gambar**. Misalnya patch berisi pinggiran pizza mungkin sangat berkaitan dengan patch pinggiran di sebelahnya. Hubungan seperti ini **tidak kita tulis sebagai aturan**;
model mempelajarinya sendiri. Kalau model mampu belajar hubungan antar-patch, harapannya ia juga memahami isi gambar dengan baik.

## Query, key, value

![Query, key, dan value berasal dari urutan yang sama, lalu diolah scaled dot-product attention](../assets/images/vit-self-attention.svg)

Attention menerima tiga input: **query**, **key**, dan **value**. Pada self-attention, ketiganya berasal dari urutan yang sama; di dalam layer masing-masing diproyeksikan (dikalikan bobot yang dipelajari),
sehingga disebut *qkv projections* di paper.

Langkah *scaled dot-product attention*:

1. Query dikalikan (perkalian matriks) dengan key. Hasilnya skor seberapa cocok tiap pasangan elemen.
2. Skor dibagi akar dimensi agar angkanya tidak terlalu besar.
3. **Softmax** mengubah skor menjadi bobot yang jumlahnya 1.
4. Bobot itu dikalikan dengan value.

## Apa maksud "multi-head"?

Proses di atas dijalankan **beberapa kali secara paralel**, masing-masing disebut *head*. Dimensi embedding dibagi antar-head; pada ViT-Base, 768 dibagi 12 head, yaitu 64 per head.
Harapannya tiap head bisa belajar jenis hubungan yang berbeda.

## Tersedia di PyTorch

Rumus di Appendix A tidak perlu ditulis satu per satu, karena PyTorch menyediakan [`torch.nn.MultiheadAttention`](https://pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html).
Lapisan yang sering dipakai biasanya sudah ada di PyTorch.

## Latihan

Cari tahu apa itu **LayerNorm** dan bagaimana bentuknya di PyTorch.

## Ringkasan

- Self-attention: tiap elemen belajar memperhatikan elemen lain di urutan yang sama.
- Multi-head: beberapa attention berjalan paralel.
