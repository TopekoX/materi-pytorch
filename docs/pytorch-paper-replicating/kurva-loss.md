# Kurva Loss ViT

## Learning objectives

- Membaca kurva loss ViT buatan sendiri.

## Menggambar kurva

```python
from helper_functions import plot_loss_curves

plot_loss_curves(results)
```

Fungsi ini menggambar dua grafik: **loss** dan **akurasi** untuk data latih dan uji di tiap epoch. Kurva loss adalah alat diagnosis terbaik untuk mengetahui apakah model underfitting atau overfitting.

## Seperti apa yang ideal?

| Kondisi | Ciri |
|---|---|
| Ideal | Loss latih dan uji turun beriringan |
| Underfitting | Loss masih tinggi |
| Overfitting | Loss latih turun, loss uji jauh di atasnya |

## Kurva kita

Tidak beraturan: loss latih turun lalu mendatar, loss uji melonjak-lonjak, dan akurasi nyaris tidak bergerak. Kesimpulannya model **sangat underfitting**, sekaligus **overfitting**
karena loss latih turun sementara loss uji tetap tinggi.

## Jalan keluarnya

Bisa menambah data atau melatih lebih lama. Tetapi bayangkan kamu bekerja di perusahaan yang hanya punya 225 gambar dan diminta hasil terbaik.
Teknik yang membantu underfitting dan overfitting sekaligus adalah **transfer learning**: memakai model yang sudah belajar dari dataset besar.

## Latihan

Buat model *feature extractor* dari ViT pre-trained di `torchvision.models`, seperti di bab Transfer Learning.

## Ringkasan

- Kurva menunjukkan underfitting dan overfitting.
- Langkah berikutnya: transfer learning.
