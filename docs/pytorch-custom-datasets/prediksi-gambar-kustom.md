# Prediksi pada Gambar Kustom

## Learning objectives

- Menyiapkan gambar kustom: tipe data, skala nilai, ukuran, dimensi batch, dan device.
- Mengenali tiga error terbesar: tipe data, bentuk, dan device.
- Mendapatkan logit prediksi dari model terlatih.

Walaupun model kita belum sebaik yang diharapkan, mencoba prediksi pada data kustom itu penting. Mari lihat apa yang terjadi jika kita langsung memprediksi.

## Error 1: tipe data

```python
model_1.eval()
with torch.inference_mode():
    model_1(custom_image_uint8.to(device))
```

Muncul `RuntimeError` karena tipe input tidak cocok: gambar `uint8`, sedangkan bobot model `torch.cuda.FloatTensor`. Data kustom harus bertipe sama dengan data latih. Perbaiki dengan
mengubah ke `float32`:

```python
custom_image = torchvision.io.read_image(str(custom_image_path)).type(torch.float32)
```

## Skala nilai

Nilai piksel sekarang antara 0 dan 255, padahal model dilatih dengan nilai antara 0 dan 1 (hasil `ToTensor`). Format gambar standar menyimpan nilai tiap kanal merah, hijau, dan biru dalam
rentang 0 sampai 255. Untuk menskalakan ke 0 sampai 1, bagi dengan 255 (nilai maksimumnya):

```python
custom_image = torchvision.io.read_image(str(custom_image_path)).type(torch.float32) / 255
```

Gambar yang ditampilkan dengan `permute(1, 2, 0)` tetap sama, tetapi ukurannya masih sangat besar.

## Error 2: bentuk

Memasukkan tensor sebesar itu ke model menimbulkan error bentuk. Kita buat pipeline transformasi untuk mengubah ukurannya. Karena gambar sudah berbentuk tensor, cukup `Resize`:

```python
from torchvision import transforms

custom_image_transform = transforms.Compose([
    transforms.Resize(size=(64, 64)),
])

custom_image_transformed = custom_image_transform(custom_image)

print(f"Original shape: {custom_image.shape}")
print(f"Transformed shape: {custom_image_transformed.shape}")
```

Bentuk berubah dari ukuran asli yang besar menjadi `torch.Size([3, 64, 64])`. Gambar yang ditampilkan jadi pecah (berpiksel kasar). Itulah yang dilihat model. Ini juga memberi petunjuk cara
memperbaiki model: jika ukuran gambar latih diperbesar (misalnya 224 × 224 daripada 64 × 64), model bisa menangani gambar yang jauh lebih jelas. Kita bertahan pada 64 × 64 agar sesuai CNN Explainer.

## Error 3: device

Setelah ukurannya benar, error berikutnya: semua tensor harus berada di device yang sama. Kita lupa memindahkan gambar ke device (`.to(device)`).

## Error 4: dimensi batch

Setelah device benar, masih ada error bentuk. Gambar yang dilewatkan ke model selama training memiliki **dimensi batch**. Jaringan saraf melakukan banyak perkalian matriks, dan jika dimensi
tidak sesuai aturan, perkaliannya gagal. Tambahkan dimensi batch dengan `unsqueeze` pada dimensi ke-0:

```python
custom_image_transformed_with_batch = custom_image_transformed.unsqueeze(dim=0)
custom_image_transformed_with_batch.shape
```

```text title="Output"
torch.Size([1, 3, 64, 64])
```

Prediksi pada satu gambar kustom berarti mengirimkannya sebagai batch berisi satu sampel.

```python
model_1.eval()
with torch.inference_mode():
    custom_image_pred = model_1(custom_image_transformed_with_batch.to(device))
custom_image_pred
```

Tidak ada error. Keluarannya adalah **logit**, yaitu keluaran mentah model: satu nilai untuk tiap kelas (pizza, steak, sushi menurut urutan `class_names`). Nilainya bergantung pada hasil training.

## Catatan penting

Untuk memprediksi data kustom, data harus **diformat sama** dengan data yang dipakai melatih model:

1. Muat gambar dan ubah menjadi tensor.
2. Tipe data sama dengan model: `torch.float32`.
3. Bentuk sama dengan data latih: `[batch, 3, 64, 64]` (kanal di depan karena ini PyTorch; urutan yang tepat adalah batch, kanal, tinggi, lebar).
4. Device sama dengan model.

Inilah tiga error terbesar di PyTorch dan deep learning: **tipe data yang salah, bentuk yang salah, dan device yang salah**. Ketiganya akan terus menyertaimu, baik untuk gambar, audio, maupun teks.

Kode yang dipakai tersebar di sekitar sepuluh sel. Di sub-bab berikutnya kita ubah logit menjadi label, lalu merangkum semuanya dalam satu fungsi.

## Ringkasan

- Siapkan gambar kustom: `float32`, nilai dibagi 255, di-resize ke 64 × 64, dipindah ke device, dan diberi dimensi batch.
- Tiga error utama: tipe data, bentuk, dan device.
- Keluaran model berupa logit mentah, satu per kelas.
