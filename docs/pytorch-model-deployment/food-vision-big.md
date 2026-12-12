# Food Vision Big

## Learning objectives

- Mengetahui sasaran proyek yang lebih besar.

## Naik tingkat

FoodVision Mini hanya mengenal tiga kelas, padahal dataset asalnya, **Food101**, punya **101 jenis makanan**: apple pie, chicken wings, gnocchi, ramen, tacos, gyoza, paella, pancakes, dan banyak lagi.

Eksperimen kecil kita sudah terbukti berhasil. Sekarang saatnya memperbesar skala: **FoodVision Big**, model terbesar sejauh ini.

| | FoodVision Mini | FoodVision Big |
|---|---|---|
| Jumlah kelas | 3 | 101 |
| Model | EffNetB2 feature extractor | EffNetB2 feature extractor |
| Data training | 450 gambar | 15.150 gambar |
| Data test | 150 gambar | 5.050 gambar |
| Demo | Gradio di Spaces | Gradio di Spaces |

Inilah pola kerja yang baik: **mulai kecil, pastikan jalan, baru perbesar**.

## Ringkasan

- Alurnya sama seperti FoodVision Mini, hanya skalanya lebih besar.
