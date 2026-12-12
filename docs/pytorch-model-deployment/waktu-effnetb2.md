# Waktu Prediksi EffNetB2

## Learning objectives

- Mengukur waktu prediksi EffNetB2 di CPU.
- Mengubah hasil menjadi DataFrame.

## Mengapa di CPU?

Saat di-deploy, belum tentu tersedia GPU (misalnya di ponsel atau server web gratis). Karena itu kita mengukur dengan `device="cpu"`.

```python
effnetb2_test_pred_dicts = pred_and_store(paths=test_data_paths,
                                          model=effnetb2,
                                          transform=effnetb2_transforms,
                                          class_names=class_names,
                                          device="cpu")
```

Setiap model harus diberi transform **miliknya sendiri**, kalau tidak hasilnya akan menyimpang.

```python
effnetb2_test_pred_dicts[:2]
```

## Menjadi DataFrame

Daftar dictionary bisa langsung diubah menjadi tabel:

```python
import pandas as pd

effnetb2_test_pred_df = pd.DataFrame(effnetb2_test_pred_dicts)
effnetb2_test_pred_df.head()
```

Kunci dictionary menjadi nama kolom. Sekarang jumlah prediksi benar mudah dihitung:

```python
effnetb2_test_pred_df.correct.value_counts()
```

Hasil dalam materi: **145 benar dari 150** gambar, sejalan dengan akurasi test sekitar 97%.

## Rata-rata waktu

```python
effnetb2_average_time_per_pred = round(effnetb2_test_pred_df.time_for_pred.mean(), 4)
print(f"EffNetB2 average time per prediction: {effnetb2_average_time_per_pred} seconds")

effnetb2_stats["time_per_pred_cpu"] = effnetb2_average_time_per_pred
effnetb2_stats
```

Waktu **sangat bergantung perangkat keras**. Di CPU Colab hasilnya sekitar 0,12 sampai 0,14 detik per gambar, kira-kira 3 sampai 4 kali di atas target 0,03 detik.
Di komputer pribadi dengan CPU Intel i9, waktunya sekitar 0,03 detik.

Belum mencapai target di Colab bukan berarti gagal. Model ini tetap bisa di-deploy. Kalau waktumu jauh berbeda, misalnya sepuluh kali lebih lambat, barulah periksa apakah ada yang salah.

## Ringkasan

- Prediksi diukur di CPU agar mirip kondisi deployment.
- EffNetB2: 145/150 benar, sekitar 0,1 detik per gambar di CPU Colab.
