# Melihat Feature Map

## Learning objectives

- Memvisualisasikan output konvolusi.
- Memahami arti `requires_grad`.

## Apa itu feature map?

Tiap kanal keluaran konvolusi menghasilkan satu "gambar" kecil berisi angka, disebut **feature map**. Kita punya 768 buah berukuran 14 x 14. Bentuk tensornya
`[batch, embedding_dim, tinggi_feature_map, lebar_feature_map]`.

Menampilkan semuanya terlalu banyak, jadi kita pilih lima secara acak:

```python
import random

random_indexes = random.sample(range(0, 768), k=5)

fig, axs = plt.subplots(nrows=1, ncols=5, figsize=(12, 12))

for i, idx in enumerate(random_indexes):
    image_conv_feature_map = image_out_of_conv[:, idx, :, :]
    axs[i].imshow(image_conv_feature_map.squeeze().detach().numpy())
    axs[i].set(xticklabels=[], yticklabels=[], xticks=[], yticks=[]);
```

Penjelasan:

- `random.sample(range(0, 768), k=5)` memilih 5 nomor berbeda antara 0 dan 767.
- `image_out_of_conv[:, idx, :, :]` mengambil satu feature map nomor `idx`.
- `squeeze()` membuang dimensi batch yang berukuran 1.
- `detach().numpy()` melepas tensor dari pelacakan gradien lalu mengubahnya ke NumPy.

!!! warning "Kenapa harus detach?"
    Matplotlib bekerja dengan NumPy, dan tensor yang melacak gradien tidak bisa langsung diubah ke NumPy. Tanpa `detach()` muncul error *Can't call numpy() on Tensor that requires grad*.

Kadang garis tepi objek pada gambar asli masih terlihat samar, kadang tidak terlihat sama sekali. Tidak apa-apa: representasi ini untuk **dipakai model**, bukan untuk ditafsirkan manusia.

## Feature map bisa dipelajari

```python
single_feature_map = image_out_of_conv[:, 0, :, :]
single_feature_map.requires_grad
```

```text title="Output"
True
```

`requires_grad=True` berarti PyTorch mencatat bagaimana angka ini dihasilkan, sehingga saat training gradiennya bisa dihitung. Ketika `optimizer.step()` dipanggil, bobot konvolusi diperbarui,
dan representasi gambar diharapkan makin baik. Ini berlaku untuk semua gambar di dataset.

## Ringkasan

- Feature map adalah representasi gambar yang bisa dipelajari.
- Gunakan `.detach().numpy()` untuk menampilkannya.
