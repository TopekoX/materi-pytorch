# Membandingkan Model

## Learning objectives

- Menggabungkan statistik kedua model dalam satu tabel.
- Menghitung rasio antar model dan mengambil keputusan.

## Tabel perbandingan

```python
df = pd.DataFrame([effnetb2_stats, vit_stats])
df["model"] = ["EffNetB2", "ViT"]
df["test_acc"] = round(df["test_acc"] * 100, 2)
df
```

- `pd.DataFrame([...])` menjadikan tiap dictionary satu baris.
- Kolom `model` diisi sesuai urutan barisnya.
- Akurasi dikalikan 100 agar mudah dibaca sebagai persen.

## Mana yang lebih baik?

| Ukuran | Arah yang baik | Pemenang |
|---|---|---|
| `test_loss` | makin rendah | ViT |
| `test_acc` | makin tinggi | ViT (sekitar 98,5% lawan 97%) |
| `number_of_parameters` | umumnya makin sedikit | EffNetB2 |
| `model_size (MB)` | makin kecil, untuk perangkat terbatas | EffNetB2 |
| `time_per_pred_cpu` | makin kecil | EffNetB2 |

Jumlah parameter perlu dibaca hati-hati: model berparameter banyak kadang tetap cepat. Dan kalau sumber daya tidak terbatas, ukuran model tidak terlalu penting.

!!! warning "Target kecepatan"
    Di CPU Colab, **kedua model belum mencapai 30 FPS**.

## Rasio

```python
pd.DataFrame(data=(df.set_index("model").loc["ViT"] / df.set_index("model").loc["EffNetB2"]),
             columns=["ViT to EffNetB2 ratios"]).T
```

- `set_index("model")` menjadikan nama model sebagai label baris.
- `.loc["ViT"]` mengambil baris ViT.
- Baris ViT dibagi baris EffNetB2, menghasilkan berapa kali lipat tiap ukuran.
- `.T` (*transpose*) menukar baris dan kolom.

Hasilnya kira-kira:

| Ukuran | ViT dibanding EffNetB2 |
|---|---|
| Akurasi | sekitar 1,01 kali |
| Jumlah parameter | sekitar 11 kali |
| Ukuran file | sekitar 11 kali |
| Waktu prediksi (CPU) | sekitar 5,5 kali |

## Keputusan

Apakah layak membayar 11 kali ukuran dan 5,5 kali waktu demi tambahan akurasi sekitar 1,5 poin persen? Untuk FoodVision Mini, **tidak**.
Kita pilih **EffNetB2**: hampir sama akuratnya, jauh lebih kecil dan cepat.

Keputusannya bisa berbeda pada masalah lain. Kalau akurasi EffNetB2 hanya, misalnya, 70%, ViT jelas patut dipertimbangkan.

## Ringkasan

- Rasio membuat selisih antar model terlihat jelas.
- EffNetB2 dipilih untuk di-deploy.
