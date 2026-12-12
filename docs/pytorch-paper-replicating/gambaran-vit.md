# Gambaran Replikasi ViT

## Learning objectives

- Memecah arsitektur menjadi input, output, layer, block, dan model.

## Jangan baca sekaligus, pecah

Paper ViT panjangnya sekitar 22 halaman. Membacanya sekaligus lalu langsung menulis kode terasa mustahil. Kuncinya: **pecah menjadi bagian kecil**, kerjakan satu per satu, lalu susun seperti balok Lego.

Bagian paper yang paling penting untuk kita:

| Bagian | Isinya |
|---|---|
| Figure 1 | Gambaran visual arsitektur |
| Section 3.1 (empat persamaan) | Rumus tiap bagian model. Kalau mau membaca satu bagian dua kali, pilih ini |
| Table 1 | Ukuran tiap varian model |
| Table 3 | Hyperparameter training |

## Empat istilah dasar

![Input masuk ke layer, beberapa layer membentuk block, beberapa block membentuk model](../assets/images/vit-layer-block-model.svg)

| Istilah | Arti | Contoh di ViT |
|---|---|---|
| Input / output | Yang masuk dan yang keluar | Tensor gambar / label kelas |
| Layer | Satu fungsi yang mengolah input menjadi output | Self-attention |
| Block | Kumpulan beberapa layer | Block Transformer encoder |
| Model (arsitektur) | Kumpulan block | ViT |

Block tetap punya input dan output, sama seperti layer. Jumlah layer dalam block bebas. Model pun begitu: menerima gambar, mengeluarkan label. Pola ini sudah kita temui di semua jaringan sebelumnya.

Yang penting: model **belajar sendiri pemetaan** dari input ke output. Tugas kita hanya menyusun layer dan block-nya.

## Contoh sebuah layer: self-attention

Di dalam layer ada fungsi. Untuk self-attention, rumusnya:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d}}\right)V$$

Fungsi ini menerima tiga input bernama **query** (Q), **key** (K), dan **value** (V). Pada *self*-attention ketiganya berasal dari data yang sama.
Tidak perlu memahami rumusnya sekarang; PyTorch sudah menyediakannya, dan kita akan membahasnya lagi pada sub-bab Multi-Head Self-Attention.

## Ringkasan

- Pecah paper menjadi input, output, layer, block, dan model.
- Bahan utama: Figure 1, empat persamaan, Table 1, dan Table 3.
