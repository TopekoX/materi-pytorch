# Visualisasi Satu Gambar

## Learning objectives

- Mengambil satu gambar dari DataLoader.
- Menampilkannya dengan matplotlib.

## Kenapa divisualisasikan?

Motonya: **visualize, visualize, visualize**. Sebelum membangun apa pun, pastikan datanya benar. Gambar ini juga akan menjadi contoh yang kita pakai sepanjang bab.

## Mengambil satu gambar

```python
image_batch, label_batch = next(iter(train_dataloader))
image, label = image_batch[0], label_batch[0]

image.shape, label.shape
```

```text title="Output"
(torch.Size([3, 224, 224]), torch.Size([]))
```

Dibaca dari dalam ke luar:

- `iter(train_dataloader)` membuat iterator, yaitu objek yang bisa mengeluarkan isi satu per satu.
- `next(...)` mengambil isi berikutnya, yaitu **satu batch** berisi gambar dan label.
- `[0]` mengambil item pertama dari batch.

Bentuk gambar `[3, 224, 224]` berarti **3 kanal warna** (merah, hijau, biru), tinggi 224, lebar 224. Bentuk label `torch.Size([])` artinya **skalar**: hanya satu angka penanda kelas.

## Menampilkan gambar

```python
plt.imshow(image.permute(1, 2, 0))   # [C, H, W] -> [H, W, C]
plt.title(class_names[label])
plt.axis(False);
```

- PyTorch menaruh kanal warna di **depan**: `[C, H, W]`.
- Matplotlib meminta kanal warna di **belakang**: `[H, W, C]`.
- `permute(1, 2, 0)` menyusun ulang: dimensi ke-1 (tinggi) jadi yang pertama, lalu ke-2 (lebar), lalu ke-0 (warna). Isi datanya tidak berubah, hanya urutan dimensinya.
- `class_names[label]` menerjemahkan angka label menjadi nama kelas.
- `plt.axis(False)` menyembunyikan sumbu agar tampilan bersih.

Gambar yang muncul bisa berbeda tiap kali sel dijalankan karena DataLoader latih mengacak urutan data.

## Ringkasan

- Satu gambar berbentuk `[3, 224, 224]`, labelnya skalar.
- `permute(1, 2, 0)` menyesuaikan urutan dimensi untuk matplotlib.
