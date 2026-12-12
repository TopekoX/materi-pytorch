# Cakupan Bab

## Learning objectives

- Mengenal proyek replikasi yang akan dikerjakan.
- Mendapat gambaran besar cara kerja ViT sebelum masuk ke detail.

## Proyeknya

Kita akan **mereplikasi Vision Transformer (ViT)** dengan PyTorch, lalu mencobanya pada proyek **Food Vision mini**: mengklasifikasikan gambar menjadi pizza, steak, atau sushi.

Di dunia kerja, ini mirip situasi ketika ada arsitektur computer vision baru terbit dan kamu diminta mencobanya pada masalah perusahaan.

## Posisi Transformer di antara jaringan yang sudah dikenal

Di awal kita membahas bahwa algoritma "dangkal" biasanya unggul pada **data terstruktur** (tabel berisi baris dan kolom), sedangkan deep learning unggul pada **data tidak terstruktur**
(gambar, audio, video), karena banyak layer memberi banyak kesempatan mempelajari representasi data.

Sejauh ini kita sudah membangun jaringan *fully connected* dan *CNN*. **Transformer** adalah jenis ketiga yang makin populer dan performanya sangat baik.
Sebelum paper ViT, Transformer terutama dipakai untuk teks.

## Gambaran cara kerja ViT

1. Gambar pizza dipotong menjadi potongan kecil berbentuk persegi yang disebut **patch**.
2. Tiap patch diubah menjadi deretan angka yang bisa dipelajari (**embedding**).
3. Deretan itu diproses oleh **Transformer encoder**, yaitu beberapa layer yang diulang-ulang.
4. Hasilnya masuk ke **MLP head**.
5. Keluarlah kelasnya: pizza, steak, atau sushi.

!!! info "Istilah: MLP"
    **MLP** (*multi-layer perceptron*) adalah jaringan *feedforward* yang terhubung penuh, yaitu jaringan "biasa" yang sudah kita bangun sejak awal. Jumlah layernya bebas, tetapi umumnya satu atau dua hidden layer.

Belum perlu paham semua istilah sekarang. Tiap langkah akan dibahas satu per satu.

## Urutan pengerjaan

1. Menyiapkan notebook dan memakai ulang kode dari bab-bab sebelumnya.
2. Memahami dan membedah paper.
3. Membangun ViT dari nol, lalu melatihnya pada data kita.
4. Membandingkannya dengan **feature extraction** memakai ViT yang sudah dilatih sebelumnya (*pre-trained*), seperti di bab Transfer Learning.

!!! tip "Cara belajar bab ini"
    Perlakukan paper seperti **resep**: baca, lalu ubah menjadi kode selangkah demi selangkah. Kalau ragu, jalankan kodenya dan lihat hasilnya.
    Bacaan pendamping yang bagus: paper *Attention is All You Need* dan tulisan *The Illustrated Transformer* dari Jay Alammar.

## Ringkasan

- Targetnya ViT buatan sendiri untuk Food Vision mini.
- Alur ViT: patch, embedding, Transformer encoder, MLP head, kelas.
