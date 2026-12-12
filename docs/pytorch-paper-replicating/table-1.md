# Membedah Table 1

## Learning objectives

- Membaca hyperparameter tiap varian ViT.

## Tiga ukuran model

Paper sering merilis beberapa ukuran dari arsitektur yang sama. **Table 1** memuat tiga varian ViT:

| Model | Layers (L) | Hidden size (D) | MLP size | Heads | Parameter |
|---|---|---|---|---|---|
| ViT-Base | 12 | 768 | 3072 | 12 | 86 juta |
| ViT-Large | 24 | 1024 | 4096 | 16 | 307 juta |
| ViT-Huge | 32 | 1280 | 5120 | 16 | 632 juta |

Semua angka ini **hyperparameter**: nilai yang kita tentukan sendiri, bukan yang dipelajari model.

| Kolom | Arti sederhana |
|---|---|
| Layers | Berapa kali block Transformer encoder ditumpuk |
| Hidden size D | Panjang deretan angka yang mewakili tiap patch |
| MLP size | Jumlah neuron (hidden unit) di dalam MLP |
| Heads | Jumlah "kepala" pada multi-head attention |

**Parameter** adalah bobot yang dipelajari. Semakin besar model, semakin banyak parameternya, dan semakin berat komputasinya. Bahkan ViT-Base jauh lebih besar daripada model-model yang kita buat sebelumnya.

## Cara membaca nama model

**ViT-B/16** berarti varian **B**ase dengan patch **16 x 16**. **ViT-L/16** berarti varian Large dengan patch 16 x 16.

Paper mencatat panjang urutan **berbanding terbalik dengan kuadrat ukuran patch**. Artinya, patch lebih kecil menghasilkan patch lebih banyak (N = HW/P²), sehingga komputasi lebih mahal.

## Pilihan kita

Kita mulai dari yang terkecil, **ViT-Base**. Kelasnya akan dibuat agar angka-angka ini bisa diganti, sehingga mudah dinaikkan ke varian Large atau Huge.
Konfigurasi Base dan Large diambil paper dari BERT, sedangkan Huge ditambahkan oleh penulis ViT.

## Ringkasan

- ViT-Base: L=12, D=768, MLP=3072, head=12, patch 16.
- Mulai kecil, naikkan skala jika perlu.
