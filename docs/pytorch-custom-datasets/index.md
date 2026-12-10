# PyTorch Custom Datasets

Bab ini membahas cara bekerja dengan dataset kustom: mengunduh dan menjelajahi data gambar, mengubahnya menjadi tensor dengan `ImageFolder` atau kelas `Dataset` buatan sendiri,
melatih model TinyVGG, mengevaluasi lewat kurva loss, mencoba data augmentation, sampai memprediksi gambar kustom.

## Isi bab

### Pengenalan

1. [Apa itu Dataset Kustom](dataset-kustom.md)
2. [Persiapan dan Device](persiapan.md)
3. [Mengunduh Data](unduh-data.md)

### Data gambar

4. [Menjelajahi Data](menjelajahi-data.md)
5. [Gambar Acak dengan PIL](gambar-acak-pil.md)
6. [Gambar dengan Matplotlib](gambar-matplotlib.md)

### Transformasi dan dataset bawaan

7. [Transformasi Data](transformasi-data.md)
8. [Visualisasi Transformasi](visualisasi-transformasi.md)
9. [ImageFolder](image-folder.md)
10. [Gambar dari Dataset Latih](visualisasi-dataset.md)
11. [DataLoader untuk Gambar](dataloader-gambar.md)

### Dataset buatan sendiri

12. [Dataset Buatan Sendiri](dataset-buatan-sendiri.md)
13. [Fungsi find_classes](find-classes.md)
14. [Kelas Dataset Kustom](kelas-dataset.md)
15. [Menguji Dataset Buatan](uji-dataset-buatan.md)
16. [Fungsi Tampilkan Gambar Acak](tampilkan-gambar-acak.md)
17. [DataLoader dari Dataset Buatan](dataloader-buatan.md)
18. [Data Augmentation](data-augmentation.md)

### Augmentasi dan model baseline

19. [Data untuk Model 0](data-model-0.md)
20. [TinyVGG dari Awal](tinyvgg-dari-awal.md)
21. [Forward Pass pada Satu Batch](forward-satu-batch.md)
22. [Ringkasan Model dengan torchinfo](torchinfo.md)

### Training dan evaluasi

23. [Fungsi Train Step dan Test Step](train-test-step.md)
24. [Fungsi Train](fungsi-train.md)
25. [Melatih Model 0](melatih-model-0.md)
26. [Kurva Loss Model 0](kurva-loss-model-0.md)
27. [Overfitting dan Underfitting](overfitting-underfitting.md)
28. [Data dengan Augmentasi](data-augmented.md)
29. [Melatih Model 1](melatih-model-1.md)

### Eksperimen dengan augmentasi

30. [Kurva Loss Model 1](kurva-loss-model-1.md)
31. [Membandingkan Kurva Model](bandingkan-kurva.md)
32. [Mengunduh Gambar Kustom](unduh-gambar-kustom.md)

### Prediksi gambar kustom

33. [Memuat Gambar Kustom](muat-gambar-kustom.md)
34. [Prediksi pada Gambar Kustom](prediksi-gambar-kustom.md)
35. [Dari Logit ke Label](logit-ke-label.md)
36. [Fungsi Prediksi dan Plot](fungsi-prediksi.md)

### Penutup

37. [Rangkuman dan Latihan](rangkuman-latihan.md)
