# Menyiapkan Model Pre-trained

## Learning objectives

- Membuat instance EfficientNet_B0 pre-trained dengan API baru.
- Mengenali tiga bagian model: `features`, `avgpool`, dan `classifier`.
- Memahami konsep *feature extractor*.

## Cara lama dan cara baru

Sebelum `torchvision` 0.13, model pre-trained dibuat seperti ini:

```python
# CARA LAMA (deprecated)
model = torchvision.models.efficientnet_b0(pretrained=True)
```

Kode ini mengunduh bobot, tetapi menampilkan peringatan: parameter `pretrained` *deprecated* sejak 0.13 dan akan dihapus. Kamu mungkin menemuinya di kode lama, tetapi akan makin sering error.

Cara baru:

```python
# Ambil bobot terbaik yang tersedia
weights = torchvision.models.EfficientNet_B0_Weights.DEFAULT

# Buat model dengan bobot tersebut
model = torchvision.models.efficientnet_b0(weights=weights).to(device)
```

- `DEFAULT` berarti bobot terbaik yang tersedia. Keuntungan API baru: sebagian model punya beberapa versi bobot (misalnya `IMAGENET1K_V1` dan `IMAGENET1K_V2`). Jika resep yang lebih baik
  muncul, kita tinggal memilih bobot lain tanpa mengubah banyak kode.
- Pastikan memakai parameter `weights` (bukan `weight`) dan cocokkan model dengan bobotnya. Jika memakai model lain, gunakan bobot untuk model itu.
- Model dari `torchvision` umumnya berasal dari makalah riset dan baru dimasukkan ke pustaka jika memang baik, jadi cukup aman diandalkan.

## Tiga bagian model

Mencetak `model` menampilkan arsitektur dengan banyak layer: konvolusi `Conv2d`, aktivasi SiLU, batch norm, dan lainnya, semuanya ada di dokumentasi PyTorch. Bandingkan dengan TinyVGG
yang kita rangkai sendiri. Dengan transfer learning, kita mendapat layer-layer yang dirancang manual oleh orang lain, dan memakainya untuk masalah kita.

Struktur utamanya ada tiga bagian:

1. **`model.features`**: banyak layer yang mengekstrak **fitur** dari gambar. Fitur bisa apa saja: misalnya pizza berbentuk bulat, steak berwarna lebih gelap, sushi biasanya kecil.
   Kita tidak mendefinisikan fitur itu; pola yang dipelajari pada ImageNet yang menentukannya. Itulah keajaiban machine learning.
2. **`model.avgpool`**: merata-ratakan dan memampatkan semua fitur menjadi **satu vektor fitur** berukuran **1280** (itu sebabnya layer linear di akhir menerima 1280 input).
3. **`model.classifier`**: kepala klasifikasi yang mengubah vektor fitur itu menjadi keluaran kelas. Layer terakhirnya adalah `Linear` dengan `out_features=1000`, karena model dilatih
   pada ImageNet yang memiliki **1000 kelas**.

Untuk masalah kita (pizza, steak, sushi), jumlah kelasnya **tiga**, jadi layer keluaran harus diubah dari 1000 menjadi 3.

## Feature extractor

Model yang kita bangun adalah **feature extractor** berbasis EfficientNet_B0 (kadang disebut *backbone*). Kita mempertahankan semua layer ekstraksi fitur apa adanya, dan hanya mengubah
layer terakhir (classifier) agar sesuai jumlah kelas kita. Vektor fitur 1280 untuk tiap gambar, yang mewakili gambar secara terkompresi berdasarkan pola dari ImageNet, diubah oleh classifier
menjadi keluaran tiga kelas.

Ada jenis transfer learning lain; dibahas di sub-bab berikutnya.

## Ringkasan

- Buat model dengan `torchvision.models.efficientnet_b0(weights=weights)`; jangan pakai `pretrained=True`.
- Tiga bagian: `features` (ekstraksi fitur), `avgpool` (vektor fitur 1280), `classifier` (keluaran 1000 kelas ImageNet).
- Feature extractor: pertahankan layer fitur, ubah layer klasifikasi menjadi 3 kelas.
