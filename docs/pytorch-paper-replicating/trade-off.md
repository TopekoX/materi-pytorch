# Model Besar vs Kecil

## Learning objectives

- Menimbang performa terhadap ukuran model.

## Perbandingan

| Model | Ukuran | Akurasi uji terbaik |
|---|---|---|
| ViT-B/16 feature extractor | sekitar 327 MB | kurang lebih sama |
| EfficientNet_B2 feature extractor | sekitar 29 MB | kurang lebih sama |

ViT sekitar **11 kali lebih besar**, sedangkan akurasi uji terbaiknya mirip. Bedanya terutama loss uji ViT sedikit lebih rendah.

!!! note "Perbandingan belum setara"
    EfficientNet_B2 tadi dilatih pada 20% data pizza, steak, sushi, sedangkan ViT pada data yang lebih sedikit. Agar adil, latih ulang ViT pada data 20% juga. Ini ada di latihan.

## Trade-off

**Trade-off** berarti mendapat sesuatu dengan mengorbankan yang lain. Sebelum memilih model untuk dipakai orang, tanyakan:

1. Apakah model muat di tempat ia akan dijalankan (web, ponsel)?
2. Apakah prediksinya cukup cepat? Model 327 MB bisa membuat pengguna menunggu lebih lama.
3. Apakah selisih performanya sepadan dengan ukuran tambahannya?

Contohnya aplikasi web pengenal makanan yang berjalan di browser tanpa GPU: model kecil yang hampir instan bisa jauh lebih nyaman daripada model besar yang hasilnya hanya sedikit lebih baik.

Kepekaan memilih seperti ini tumbuh dengan pengalaman. Deployment dibahas lebih jauh pada tahap berikutnya.

## Ringkasan

- Model terakurat belum tentu yang terbaik untuk dipakai.
- Pertimbangkan performa **dan** batasan tempat model berjalan.
