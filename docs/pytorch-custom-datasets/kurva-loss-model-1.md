# Kurva Loss Model 1

## Learning objectives

- Memplot kurva loss `model_1` dan membacanya.
- Menilai apakah model underfitting, overfitting, atau keduanya.
- Menentukan eksperimen berikutnya.

Salah satu cara terbaik untuk mengevaluasi performa model dari waktu ke waktu adalah memplot kurva loss. Kurva loss juga memberi gambaran visual apakah model *underfitting* atau *overfitting*.

```python
plot_loss_curves(model_1_results)
```

Fungsi `plot_loss_curves` sudah kita buat sebelumnya.

## Membaca hasilnya

Arah ideal kurva loss adalah turun dari waktu ke waktu, karena loss mengukur seberapa salah model kita. Pada `model_1`:

- **Loss uji tampak naik**, bukan turun, sehingga ini bukan arah yang kita inginkan.
- Kurva akurasi naik-turun tidak beraturan. Mungkin waktunya belum cukup panjang untuk mengukurnya.

Eksperimen yang bisa dilakukan: latih `model_0` dan `model_1` lebih lama (lebih banyak epoch), lalu lihat apakah kurvanya mendatar.

**Apakah model underfitting atau overfitting? Mungkin keduanya.** Loss bisa lebih rendah, jadi ada underfitting. Tetapi loss uji jauh lebih tinggi daripada loss latih, jadi ada juga overfitting.
Jadi modelnya belum bekerja dengan baik.

## Apa yang bisa dicoba?

Lihat kembali sub-bab tentang kurva loss ideal. Untuk **overfitting**: tambah data, sederhanakan model, atau transfer learning (bab berikutnya). Untuk **underfitting**:

- Tambah layer, misalnya blok konvolusi ketiga.
- Tambah hidden unit per layer. Sekarang 10; coba 64 atau lebih.
- Latih lebih lama. Ini yang paling mudah dicoba dengan fungsi training kita. Misalnya 20 epoch.

Silakan bereksperimen dan lihat apakah kurva loss makin mendekati bentuk ideal.

Berikutnya, kita bandingkan hasil kedua eksperimen secara berdampingan. Kita sudah melihat hasil masing-masing, dan kita tahu keduanya bisa diperbaiki, tetapi cara yang baik untuk membandingkan
semua eksperimen adalah melihat hasil model berdampingan.

## Ringkasan

- Kurva loss `model_1` menunjukkan loss uji naik, jauh di atas loss latih.
- Model tampak underfitting sekaligus overfitting.
- Eksperimen berikutnya: tambah layer atau hidden unit, atau latih lebih lama.
