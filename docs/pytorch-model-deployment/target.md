# Target Eksperimen

## Learning objectives

- Menetapkan target akurasi dan kecepatan.
- Menghitung batas waktu prediksi dari FPS.

## Target

| Target | Nilai |
|---|---|
| **Akurat** | akurasi test **95% atau lebih** |
| **Cepat** | mendekati real time: **30 FPS atau lebih** |

Mengapa 95%? Kita hanya punya tiga kelas. Akurasi 50% tentu jauh dari cukup. Ukuran "bagus" bergantung pada masalahnya: untuk deteksi penipuan, mungkin dituntut 99,99%.

Mengapa 30 FPS? Mata manusia kira-kira menangkap 30 sampai 60 frame per detik. Kalau prediksi secepat 30 FPS, pengguna merasakannya seolah seketika. Kita pakai batas bawahnya agar sederhana.

!!! info "Istilah: FPS dan latency"
    **FPS** (*frames per second*) adalah jumlah gambar yang diproses per detik. **Latency** adalah waktu untuk satu prediksi.

Hubungan keduanya:

```python
print(1 / 30)
```

```text title="Output"
0.03333333333333333
```

Jadi 30 FPS berarti tiap prediksi harus selesai dalam sekitar **0,03 detik** (kira-kira 30 milidetik).

## Dua kandidat model

1. **EfficientNet-B2 feature extractor**, model terbaik pada eksperimen di bab Experiment Tracking.
2. **ViT feature extractor**, seperti di bab Paper Replicating.

Keduanya dilatih pada data yang sama, lalu yang paling mendekati target akan di-deploy. Kita lebih mengutamakan **kecepatan**: model 90% dengan 25 FPS bisa lebih disukai daripada model 98% dengan 2 FPS.

## Mengapa hanya dua?

Kemungkinan eksperimen tidak ada habisnya. Kalau terus mencoba, kita tidak pernah sampai ke deployment. Padahal **deployment sama pentingnya dengan training**.
Lebih baik cepat punya sesuatu yang jalan, lalu diperbaiki belakangan.

## Ringkasan

- Target: akurasi 95%+ dan sekitar 0,03 detik per prediksi.
- Kandidat: EfficientNet-B2 dan ViT.
