# Model Baseline dan Flatten

## Learning objectives

- Memahami apa itu model baseline dan mengapa dimulai dari yang sederhana.
- Memahami cara kerja layer `nn.Flatten`.
- Mengubah gambar `[1, 28, 28]` menjadi vektor fitur.

## Model baseline

Data sudah siap: sudah menjadi tensor lewat `torchvision.transforms` dan dimuat oleh `DataLoader`. (Kita tidak memakai
`torch.utils.data.Dataset` sendiri karena `torchvision.datasets` sudah menyediakannya untuk FashionMNIST.) Langkah di alur
kerja berikutnya adalah membangun atau memilih model.

Saat memulai serangkaian eksperimen machine learning, praktik terbaiknya adalah memulai dari **model baseline**: model
sederhana yang akan kita coba kalahkan dengan model atau eksperimen berikutnya. Mulailah sederhana, lalu tambahkan
kompleksitas jika perlu. Jaringan saraf sangat kuat sehingga cenderung "terlalu bagus" pada dataset kita, yang disebut
*overfitting* (dibahas nanti). Maka model pertama adalah baseline, lalu kita memperbaikinya lewat eksperimen. Alur
kerjanya hanya panduan, bukan aturan baku.

## Layer `nn.Flatten`

Kita akan memperkenalkan layer baru: **flatten**. Menurut dokumentasi, `nn.Flatten` meratakan rentang dimensi
berkelanjutan dari sebuah tensor, dan dirancang untuk dipakai dengan `nn.Sequential`. Layer ini adalah modul `nn` yang
bisa dipakai sendiri.

```python
# Buat layer flatten
flatten_model = nn.Flatten()

# Ambil satu sampel
x = train_features_batch[0]
x.shape
```

```text title="Output"
torch.Size([1, 28, 28])
```

```python
# Ratakan sampel
output = flatten_model(x)  # forward pass di dalam layer flatten

print(f"Shape before flattening: {x.shape} -> [color_channels, height, width]")
print(f"Shape after flattening: {output.shape} -> [color_channels, height*width]")
```

```text title="Output"
Shape before flattening: torch.Size([1, 28, 28]) -> [color_channels, height, width]
Shape after flattening: torch.Size([1, 784]) -> [color_channels, height*width]
```

Bentuk berubah dari `[1, 28, 28]` menjadi `[1, 784]`. Semua nilai kini ada dalam satu vektor besar (dan `squeeze()`
akan membuang dimensi tambahan). Angka 784 berasal dari 28 × 28: satu nilai per piksel.

Konsepnya mirip dengan contoh sebelumnya (mobil swakemudi yang menyandikan delapan kamera menjadi satu ruang vektor):
kita mengondensasi informasi menjadi satu ruang vektor tunggal. Kasus kita lebih sederhana karena hanya satu gambar.

## Mengapa diratakan?

Karena baseline kita memakai **layer linear**, dan layer linear tidak bisa menangani data multidimensi seperti ini. Ia
mengharapkan **satu vektor** sebagai input. Itulah tugas `nn.Flatten`: memadatkan gambar menjadi satu vektor fitur sebelum
masuk ke layer linear.

## Ringkasan

- Model baseline adalah model sederhana yang akan diperbaiki oleh eksperimen berikutnya.
- `nn.Flatten` mengubah `[1, 28, 28]` menjadi `[1, 784]` (tinggi × lebar menjadi satu dimensi).
- Layer linear butuh input berupa satu vektor, sehingga gambar harus diratakan dulu.
