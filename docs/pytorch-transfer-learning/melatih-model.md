# Melatih Model Transfer Learning

## Learning objectives

- Melatih feature extractor EfficientNet_B0 dengan fungsi `engine.train`.
- Membandingkan hasilnya dengan TinyVGG.
- Memahami bahwa angka bisa berbeda antar lingkungan.

Kita sudah punya model feature extractor: layer dasar EfficientNet_B0 dibekukan (pre-trained pada ImageNet), dan classifier head diganti menjadi tiga kelas. Dari model asli yang punya sekitar
5 juta parameter trainable, kini hampir semua parameter beku dan hanya layer keluaran yang dilatih. Training seharusnya cepat. Mari lihat apakah model ini mengalahkan TinyVGG.

## Loss dan optimizer

```python
# Loss function dan optimizer
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(params=model.parameters(), lr=0.001)
```

Karena skrip `going_modular` sudah diimpor, kita memakai `engine.train` yang memanggil `train_step` dan `test_step`.

## Melatih

```python
# Atur seed acak
torch.manual_seed(42)
torch.cuda.manual_seed(42)

# Mulai timer
from timeit import default_timer as timer
start_time = timer()

# Latih model (5 epoch dulu; bisa ditambah)
results = engine.train(model=model,
                       train_dataloader=train_dataloader,
                       test_dataloader=test_dataloader,
                       optimizer=optimizer,
                       loss_fn=loss_fn,
                       epochs=5,
                       device=device)

# Akhiri timer
end_time = timer()
print(f"[INFO] Total training time: {end_time - start_time:.3f} seconds")
```

Hanya beberapa baris, tetapi fungsionalitasnya sama dengan seluruh loop training di bab sebelumnya, karena kita memakai ulang kode sendiri.

## Hasil

Angka persisnya bergantung pada lingkungan dan hardware (meski seed sudah diatur), tetapi polanya jelas: akurasi uji naik cepat dan loss uji turun. Pada percobaan sumber, akurasi uji mendekati
90% hanya dalam lima epoch dan belasan detik di GPU Colab. Jangan khawatir jika angkamu sedikit berbeda; yang penting trennya: akurasi uji naik dan loss uji turun.

Sebagai pembanding, TinyVGG di bab Custom Datasets hanya mencapai akurasi yang jauh lebih rendah, dan butuh waktu lebih lama. Model transfer learning mengalahkannya dengan telak:
semua layer pre-trained itu berkontribusi sehingga akurasi hampir 90%. Model seperti ini sudah layak dipertimbangkan untuk dipakai.

Tetapi jangan hanya percaya angka di halaman. Kita lanjut mengevaluasi model dengan kurva loss dan prediksi visual.

## Ringkasan

- Latih feature extractor dengan `engine.train(...)`: loss `CrossEntropyLoss`, optimizer Adam (lr 0,001), 5 epoch.
- Akurasi uji naik cepat dan jauh melampaui TinyVGG, walau hanya 3.843 parameter yang dilatih.
- Angka bisa berbeda antar lingkungan; perhatikan trennya.
