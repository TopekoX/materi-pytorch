# Rencana Bab

## Learning objectives

- Mengetahui apa yang akan dibuat di bab ini.
- Memahami urutan langkahnya.

## Apa yang kita buat?

Kita akan men-deploy dua aplikasi web:

1. **FoodVision Mini**: mengenali foto **pizza, steak, atau sushi**.
2. **FoodVision Big**: mengenali **101 jenis makanan**.

Keduanya bisa dibuka lewat browser dan dibagikan kepada siapa saja.

## Skenario FoodVision Mini

Kita ingin model yang **akurat**, **cepat**, dan memberi prediksi secara **online**. Idealnya model berjalan di ponsel (on device).

## Langkah-langkah

1. Menyiapkan notebook dan mengimpor kode yang sudah pernah kita tulis.
2. Mengunduh data.
3. Membuat dua kandidat model: **EfficientNet-B2** dan **Vision Transformer (ViT)**, keduanya sebagai feature extractor.
4. Membandingkan akurasi, ukuran, dan kecepatan keduanya.
5. Membuat demo dengan **Gradio**.
6. Menyusun file aplikasi dan mengunggahnya ke **Hugging Face Spaces**.
7. Mengulanginya untuk 101 kelas makanan.

Kita akan menulis kodenya di **Google Colab**.

## Ringkasan

- Dua aplikasi: FoodVision Mini dan FoodVision Big.
- Eksperimen dulu, pilih model terbaik, baru deploy.
