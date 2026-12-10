# Loss dan Optimizer V1

## Learning objectives

- Menyiapkan loss function, optimizer, dan metrik untuk `model_1`.
- Memahami praktik mengubah satu hal per eksperimen.
- Mengulang peran loss function dan optimizer.

Kita sudah membuat model baru. Sekarang kita siapkan loss function, optimizer, dan metrik evaluasinya. Ini sama persis dengan
`model_0`, jadi tidak perlu penjelasan panjang.

```python
from helper_functions import accuracy_fn

# Loss function untuk klasifikasi multiclass
loss_fn = nn.CrossEntropyLoss()

# Optimizer: parameternya dari model_1
optimizer = torch.optim.SGD(params=model_1.parameters(),
                            lr=0.1)
```

- Loss function: `nn.CrossEntropyLoss`, karena ini klasifikasi multiclass.
- Optimizer: `torch.optim.SGD` dengan `params=model_1.parameters()` dan learning rate yang **sama** seperti model sebelumnya.
- Metrik: `accuracy_fn` dari `helper_functions.py`, karena akurasi salah satu metrik klasifikasi dasar.

!!! tip "Ubah satu hal per eksperimen"
    Jika kamu menjalankan beberapa eksperimen, sebaiknya hanya mengubah satu atau beberapa hal saja per eksperimen, agar kamu tahu
    apa yang sebenarnya memengaruhi model, baik membuatnya lebih baik maupun tidak. Di sini kita hanya mengubah modelnya (menambahkan
    ReLU) dan memindahkannya ke GPU.

Kuis singkat:

- **Loss function** mengukur seberapa salah model.
- **Optimizer** memperbarui parameter model untuk mengurangi loss.
- **Fungsi akurasi** mengukur akurasi model.

Berikutnya kita butuh training loop. Kita sudah menghabiskan banyak waktu menulisnya, dan saat membuat `eval_model` kita
memperlihatkan manfaat menjadikan kode sebagai fungsi. Maka, loop training dan testing pun akan dibungkus fungsi: `train_step`
dan `test_step`. Keduanya butuh parameter; coba pikirkan apa saja, lalu kita kerjakan bersama.

## Ringkasan

- `model_1` memakai loss, optimizer, dan learning rate yang sama dengan `model_0`.
- Ubah sedikit hal per eksperimen agar sebab-akibat jelas.
- Langkah berikut: membungkus training dan testing loop menjadi fungsi.
