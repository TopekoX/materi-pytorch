# Rangkuman dan Latihan

## Learning objectives

- Merangkum perjalanan dan poin utama bab ini.
- Mengenal latihan dan bahan tambahan.

## Perjalanan kita

1. Memahami paper dan memecahnya: Figure 1, empat persamaan, Table 1 dan 3.
2. Persamaan 1: gambar menjadi patch embedding, ditambah class token dan posisi.
3. Persamaan 2 dan 3: MSA block dan MLP block, disatukan menjadi encoder.
4. Persamaan 4: MLP head, lalu merakit class `ViT`.
5. Melatih dari nol (hasilnya buruk), mencari penyebabnya.
6. Memakai ViT pre-trained (hasilnya jauh lebih baik), menyimpan, dan memprediksi.

## Poin utama

- Paper baru terbit setiap hari dan tidak mungkin diikuti semua. Persempit sesuai masalahmu.
- Sebuah paper berisi hasil kerja berbulan-bulan. Wajar jika tidak langsung paham; setiap membaca ulang akan menemukan hal baru.
- Mereplikasi paper berarti mengubah **teks, rumus, dan gambar menjadi kode**.
- Pecah paper menjadi **input, output, layer, block, dan model**.
- Model pre-trained tersedia untuk banyak arsitektur, dan lewat transfer learning sering berkinerja sangat baik dengan data sedikit.
- Model lebih besar umumnya lebih baik, tetapi lebih berat. Timbang dengan kebutuhan deployment.

## Latihan

Di repositori materi ada template notebook latihan nomor delapan beserta contoh solusinya. Di antaranya:

1. Buat ulang arsitektur ViT kita memakai layer Transformer **bawaan PyTorch**.
2. Jadikan ViT buatan sendiri sebagai **skrip Python**, misalnya `vit.py`, agar bisa diimpor dengan `from vit import ViT`.

Kerjakan sendiri dulu sebelum melihat solusi.

## Bahan tambahan

- Implementasi ViT milik PyTorch di repositori `torchvision`.
- *The Illustrated Transformer* dari Jay Alammar.
- Tulisan tentang layer normalization.
- Paper *Attention is All You Need*.
- Kanal YouTube Yannic Kilcher untuk pembahasan visual paper, termasuk paper ViT.

## Ringkasan

- ViT sudah direplikasi dari nol, dan versi pre-trained jauh lebih kuat pada data kecil.
- Keterampilan yang dibawa pulang: cara mengubah paper menjadi kode.
