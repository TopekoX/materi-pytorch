# Sumber Model Pre-trained

## Learning objectives

- Mengenal tempat mencari model pre-trained.
- Mengetahui model klasifikasi yang tersedia di `torchvision.models`.
- Memahami rencana bab ini.

## Tempat mencari

1. **Pustaka domain PyTorch**: `torchvision` (model visi), `torchtext` (teks), `torchaudio` (audio), dan `torchrec` (rekomendasi). Dokumentasi `torchvision` punya bagian *Models and
   pre-trained weights* yang berisi banyak model pre-trained.
2. **PyTorch Image Models (`timm`)**: pustaka visi komputer yang sangat bagus.
3. **Hugging Face Hub**: cepat menjadi tempat utama untuk model pre-trained pada hampir semua tugas, mulai dari klasifikasi dan segmentasi gambar, penerjemahan, klasifikasi token (NLP),
   kemiripan kalimat, sampai klasifikasi audio.
4. **Papers with Code (State of the Art / SOTA)**: tempat melihat riset machine learning terbaru untuk berbagai masalah (visi komputer, NLP, medis, deret waktu, dan lain-lain) beserta benchmark-nya.
   SOTA berarti riset dengan kinerja terbaik.

Saat memulai masalah machine learning, sangat dianjurkan melihat sumber-sumber ini dahulu untuk tahu apa yang sudah berhasil, supaya kamu punya awal yang lebih baik.

Kita fokus pada PyTorch murni, jadi memakai pustaka domain PyTorch. Di `torchvision.models` untuk klasifikasi gambar tersedia banyak model: AlexNet, ConvNeXt, DenseNet, EfficientNet
(termasuk EfficientNet_B2 dan V2), MobileNet (termasuk V3), Swin Transformer, Vision Transformer, dan lainnya. Tidak perlu hafal nama arsitekturnya; semuanya bisa diakses lewat kode PyTorch.

## Rencana bab

Secara garis besar, bab ini membahas:

- menyiapkan notebook dengan **mengimpor kode yang sudah kita tulis**, terutama dari bab Going Modular, bukan menulis ulang dari awal;
- memperkenalkan transfer learning dengan kode PyTorch (sudah dibahas secara konsep, sekarang praktik);
- menyesuaikan model pre-trained untuk kasus kita, *Food Vision Mini* (tujuan keseluruhan: membuat model klasifikasi gambar terbaik yang kita bisa, dimulai dari dataset pizza, steak, dan sushi);
- mengevaluasi model transfer learning;
- membuat prediksi pada data kustom.

## Ringkasan

- Sumber model pre-trained: pustaka domain PyTorch, `timm`, Hugging Face Hub, dan Papers with Code (SOTA).
- `torchvision.models` menyediakan banyak arsitektur klasifikasi gambar beserta bobot pre-trained.
- Bab ini memakai ulang kode dari bab-bab sebelumnya, terutama Going Modular.
