# Loss dan Optimizer V2

## Learning objectives

- Menyiapkan loss function, metrik, dan optimizer untuk `model_2`.
- Mengingat posisi langkah ini dalam alur kerja PyTorch.

Posisi kita di alur kerja: data siap, model dibangun dan sudah kita telusuri. Selanjutnya **memilih loss function dan optimizer**, lalu melatih
CNN. Kita belum tahu apakah ia berhasil pada dataset kita (FashionMNIST), jadi kita harus mencobanya.

```python
from helper_functions import accuracy_fn

# Loss function / metrik evaluasi / optimizer
loss_fn = nn.CrossEntropyLoss()  # klasifikasi multiclass
optimizer = torch.optim.SGD(params=model_2.parameters(),
                            lr=0.1)
```

- `accuracy_fn` sudah pernah diimpor, tetapi kita impor lagi agar lengkap.
- `nn.CrossEntropyLoss` karena masalahnya klasifikasi multiclass.
- `torch.optim.SGD` dengan parameter dari `model_2.parameters()` dan learning rate `0.1`, sama seperti model sebelumnya.

Untuk mengingat apa yang dioptimalkan: `model_2.state_dict()` berisi banyak bobot dan bias acak (misalnya dari layer konvolusi dan layer linear).
Parameter inilah yang kita optimalkan agar bisa memprediksi dataset FashionMNIST.

Tantangan: pakai `train_step` dan `test_step` untuk melatih `model_2`. Kita kerjakan bersama di sub-bab berikutnya.

## Ringkasan

- `model_2` memakai `CrossEntropyLoss`, `SGD` (lr 0,1), dan `accuracy_fn`, sama seperti model sebelumnya.
- Fungsi `train_step` dan `test_step` siap dipakai untuk melatihnya.
