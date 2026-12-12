# PyTorch Paper Replicating

Bab ini adalah proyek besar kedua: **mereplikasi paper riset**. Kita mengubah paper Vision Transformer (ViT) menjadi kode PyTorch, melatihnya pada data pizza, steak, dan sushi,
lalu membandingkannya dengan ViT pre-trained.

## Isi bab

### Pengenalan

1. [Apa itu Paper Riset ML](apa-itu-paper.md)
2. [Kenapa Mereplikasi Paper](kenapa-replikasi.md)
3. [Mencari Paper dan Kode](sumber-paper.md)
4. [Cakupan Bab](cakupan-bab.md)

### Persiapan

5. [Persiapan Notebook](persiapan-notebook.md)
6. [Mengunduh Data](unduh-data.md)
7. [Membuat DataLoader](dataloader.md)
8. [Visualisasi Satu Gambar](visualisasi-gambar.md)

### Membedah paper

9. [Gambaran Replikasi ViT](gambaran-vit.md)
10. [Membedah Figure 1](figure-1.md)
11. [Empat Persamaan](empat-persamaan.md)
12. [Membedah Persamaan 1](persamaan-1.md)
13. [Membedah Persamaan 2 dan 3](persamaan-2-3.md)
14. [Membedah Persamaan 4](persamaan-4.md)
15. [Membedah Table 1](table-1.md)

### Persamaan 1: patch dan posisi

16. [Menghitung Bentuk Input dan Output](bentuk-input-output.md)
17. [Membagi Gambar Menjadi Patch](membagi-patch.md)
18. [Patch Embedding dengan Conv2d](patch-embedding-conv.md)
19. [Melihat Feature Map](feature-map.md)
20. [Meratakan Feature Map](flatten-patch.md)
21. [Melihat Vektor Embedding](vektor-embedding.md)
22. [Layer PatchEmbedding](layer-patch-embedding.md)
23. [Class Token](class-token.md)
24. [Position Embedding](position-embedding.md)
25. [Menyatukan Persamaan 1](menyatukan-persamaan-1.md)

### Persamaan 2 dan 3: encoder

26. [Multi-Head Self-Attention](multi-head-attention.md)
27. [Layer Normalization](layer-norm.md)
28. [Blok MSA](blok-msa.md)
29. [Menguji Blok MSA](uji-blok-msa.md)
30. [Gambaran Blok MLP](gambaran-mlp.md)
31. [Blok MLP](blok-mlp.md)
32. [Gambaran Transformer Encoder](gambaran-encoder.md)
33. [Blok Transformer Encoder](blok-encoder.md)
34. [Encoder Bawaan PyTorch](encoder-bawaan.md)

### ViT lengkap

35. [Menyusun Kelas ViT](membangun-vit.md)
36. [Forward Method ViT](forward-vit.md)
37. [Ringkasan Model ViT](ringkasan-vit.md)

### Training

38. [Loss dan Optimizer](loss-optimizer.md)
39. [Melatih ViT Buatan Sendiri](melatih-vit.md)
40. [Yang Kurang dari Training Kita](yang-kurang.md)
41. [Kurva Loss ViT](kurva-loss.md)

### Transfer learning

42. [ViT Pre-trained](vit-pretrained.md)
43. [Data untuk ViT Pre-trained](data-pretrained.md)
44. [Melatih ViT Pre-trained](melatih-pretrained.md)
45. [Menyimpan dan Cek Ukuran](ukuran-model.md)
46. [Model Besar vs Kecil](trade-off.md)
47. [Prediksi Gambar Kustom](prediksi-gambar.md)

### Penutup

48. [Rangkuman dan Latihan](rangkuman-latihan.md)
