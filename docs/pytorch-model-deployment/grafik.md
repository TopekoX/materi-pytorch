# Grafik Trade-off

## Learning objectives

- Memvisualisasikan akurasi terhadap waktu prediksi.
- Memahami trade-off kecepatan dan kinerja.

## Membuat grafik

```python
# 1. Scatter plot; ukuran titik mengikuti ukuran model
fig, ax = plt.subplots(figsize=(12, 8))
scatter = ax.scatter(data=df,
                     x="time_per_pred_cpu",
                     y="test_acc",
                     c=["blue", "orange"],
                     s="model_size (MB)")

# 2. Judul dan label
ax.set_title("FoodVision Mini Inference Speed vs Performance", fontsize=18)
ax.set_xlabel("Prediction time per image (seconds)", fontsize=14)
ax.set_ylabel("Test accuracy (%)", fontsize=14)
ax.tick_params(axis='both', labelsize=12)
ax.grid(True)

# 3. Tulis nama model di dekat titiknya
for index, row in df.iterrows():
    ax.annotate(text=row["model"],
                xy=(row["time_per_pred_cpu"]+0.0006, row["test_acc"]+0.03),
                size=12)

# 4. Legenda ukuran model
handles, labels = scatter.legend_elements(prop="sizes", alpha=0.5)
model_size_legend = ax.legend(handles,
                              labels,
                              loc="lower right",
                              title="Model size (MB)",
                              fontsize=12)

# Simpan lalu tampilkan
!mkdir images/
plt.savefig("images/09-foodvision-mini-inference-speed-vs-performance.jpg")
plt.show()
```

| Argumen | Arti |
|---|---|
| `x`, `y` | Kolom untuk sumbu datar dan tegak |
| `c` | Warna tiap titik, sesuai urutan baris |
| `s` | Ukuran tiap titik |
| `xy` | Koordinat tulisan; ditambah sedikit agar tidak menimpa titik |

!!! note "`text` atau `s`?"
    Argumen teks pada `annotate` berbeda antar versi matplotlib. Kalau `text=` error di versimu, coba `s=`.

## Membaca grafik

![Grafik skematis trade-off antara akurasi dan waktu prediksi](../assets/images/deploy-tradeoff.svg)

Posisi paling ideal ada di **kiri atas**: akurasi tinggi dan waktu prediksi kecil. ViT berada lebih atas (lebih akurat) tetapi jauh ke kanan (lebih lambat) dan titiknya besar.
EffNetB2 sedikit di bawah, jauh di kiri, dan titiknya kecil.

Model besar punya kapasitas belajar lebih tinggi sehingga akurasinya lebih baik, tetapi dibayar dengan kecepatan. Ini tidak selalu terjadi,
dan banyak penelitian berusaha mendorong model ke pojok kiri atas.

Grafik seperti ini berguna untuk menjelaskan keputusan kepada rekan satu tim.

## Ringkasan

- Trade-off: kinerja naik sering dibayar dengan kecepatan dan ukuran.
- Visualisasi membuat alasan memilih EffNetB2 mudah dipahami.
