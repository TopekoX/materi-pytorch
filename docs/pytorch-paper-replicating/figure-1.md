# Membedah Figure 1

## Learning objectives

- Membaca arsitektur ViT dari Figure 1.
- Mengenal istilah embedding, normalisasi, attention, MLP, dan residual connection.

## Pertanyaan pertama: apa input dan outputnya?

Setiap menemui arsitektur baru, cari dulu **apa yang masuk** dan **apa yang keluar**. Pada ViT: sebuah gambar masuk, dan nama kelas keluar.

![Arsitektur ViT: gambar dipotong menjadi patch, di-embed, diberi class token dan posisi, masuk ke Transformer encoder, lalu MLP head](../assets/images/vit-architecture.svg)

## Mengikuti alurnya

1. **Gambar dibagi menjadi patch** berukuran tetap. Patch adalah potongan persegi kecil dari gambar.
2. **Tiap patch di-embed secara linear.** Nilai piksel tidak langsung dimasukkan, tetapi diubah dulu menjadi representasi yang bisa dipelajari.
3. **Ditambahkan position embedding**, supaya model tahu letak tiap patch.
4. **Urutan vektor masuk ke Transformer encoder.**
5. **Untuk klasifikasi**, ditambahkan satu **class token** yang bisa dipelajari.
6. **MLP head** mengubah hasilnya menjadi kelas.

## Istilah penting

**Embedding** adalah representasi berupa deretan angka yang **bisa dipelajari**: dimulai dari angka acak, lalu diperbaiki selama training. Ini salah satu konsep paling kuat di machine learning.
Setiap membaca kata *learnable* di paper, pikirkan: angka yang akan diperbarui saat training.

**Norm** (LayerNorm) adalah layer yang menyeragamkan sebaran angka.

**Multi-head attention** adalah mekanisme yang membuat tiap patch bisa "memperhatikan" patch lain.

**MLP** adalah beberapa layer linear yang ditumpuk. Di paper ini jumlahnya dua.

**Residual connection** (atau *skip connection*) adalah panah yang melompati sebuah bagian: input bagian itu **dijumlahkan** ke outputnya. Di gambar ditandai `+`.

## Isi Transformer encoder

Bagian encoder terdiri dari dua block:

- **MSA block**: LayerNorm lalu multi-head attention.
- **MLP block**: LayerNorm lalu MLP.

Keduanya membentuk satu block encoder, dan block encoder ini **ditumpuk L kali** (L = 12 untuk model terkecil).

## Versi Food Vision mini

Paper melatih model pada ImageNet, sehingga contoh kelasnya burung, bola, dan mobil. Di proyek kita alurnya sama, hanya keluarannya pizza, steak, atau sushi.

## Ringkasan

- Alur ViT: patch, embedding, posisi, encoder (diulang), MLP head.
- Encoder berisi MSA block dan MLP block, masing-masing dengan residual connection.
