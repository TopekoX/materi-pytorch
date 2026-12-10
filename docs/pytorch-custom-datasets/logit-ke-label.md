# Dari Logit ke Label

## Learning objectives

- Mengubah logit menjadi probabilitas prediksi dengan softmax.
- Mengubah probabilitas menjadi label dengan argmax.
- Memetakan label ke nama kelas.

Setelah mendapat logit mentah, kita ubah menjadi label prediksi.

## Logit menjadi probabilitas

```python
custom_image_pred_probs = torch.softmax(custom_image_pred, dim=1)
custom_image_pred_probs
```

Softmax dipakai karena ini klasifikasi multiclass. Dimensi 1 dipilih karena itu dimensi yang berisi nilai per kelas (kurung dalam pada tensor).

Probabilitasnya tampak **menyebar** di antara semua kelas. Idealnya model memberi probabilitas besar pada kelas yang benar (misalnya 0,8 atau lebih). Karena modelnya belum bagus, probabilitas
tersebar. Tetapi tujuan kita di sini hanya melihat alur prediksi pada data kustom.

## Probabilitas menjadi label

```python
custom_image_pred_label = torch.argmax(custom_image_pred_probs, dim=1)
custom_image_pred_label
```

Hasilnya indeks dengan nilai tertinggi (pada percobaan ini indeks `0`). Tensor ini masih berada di device CUDA.

## Label menjadi nama kelas

```python
custom_image_pred_class = class_names[custom_image_pred_label.cpu()]
custom_image_pred_class
```

Kita memindahkannya ke CPU, karena kalau tidak, bisa muncul error saat mengindeks list Python dengan tensor di GPU. Hasilnya `'pizza'`: prediksi yang benar.

Namun, karena probabilitasnya tersebar, hasil ini hampir sama baiknya dengan menebak. Meski begitu, model kita mendapat acungan dua jempol bahkan pada gambar 64 × 64.

## Tantangan

Kode sudah banyak dan berserakan. Cobalah merangkumnya jadi satu fungsi: menerima path gambar, membuat model memprediksi, lalu menampilkan gambar dengan prediksi sebagai judulnya. Langkahnya:

1. Impor gambar dengan `torchvision.io.read_image`.
2. Ubah tipe data (`float32`, dibagi 255), ubah bentuk, dan pindahkan ke device.
3. Plot gambar dengan prediksi sebagai judul.

Kita kerjakan bersama di sub-bab berikutnya.

## Ringkasan

- Logit → `torch.softmax(..., dim=1)` → probabilitas → `torch.argmax(..., dim=1)` → label → `class_names[label.cpu()]`.
- Pindahkan label ke CPU sebelum dipakai untuk mengindeks list.
- Probabilitas yang menyebar menandakan model belum yakin.
