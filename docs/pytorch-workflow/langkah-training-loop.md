# Langkah Training Loop

## Learning objectives

- Memahami langkah-langkah di dalam training loop PyTorch.
- Memahami arti *forward pass*, *epoch*, gradien, dan mode training.
- Mengetahui peran `loss.backward()` dan `optimizer.step()`.

Training loop adalah inti cara model belajar. Langkahnya cukup banyak, jadi wajar jika awalnya terasa
membingungkan. Setelah dilatih beberapa kali, kamu akan hafal. Nanti training loop juga bisa dibungkus menjadi
fungsi, sehingga cukup ditulis sekali.

## Langkah-langkahnya

Mulai dengan **loop melalui data** beberapa kali. Model awalnya memberi prediksi acak, lalu kita memperbaikinya.
Di dalam loop, lima langkah berikut dijalankan:

1. **Forward pass**: data melewati method `forward` model untuk membuat prediksi.
2. **Hitung loss**: bandingkan prediksi dengan label sebenarnya.
3. **`optimizer.zero_grad()`**: nolkan gradien.
4. **`loss.backward()`**: backpropagation, menghitung gradien setiap parameter terhadap loss.
5. **`optimizer.step()`**: gradient descent, menyesuaikan parameter.

![Langkah training loop](../assets/images/training-loop.svg)

### Forward pass

Forward pass adalah data bergerak dari input layer ke output layer, melewati fungsi `forward`. Disebut juga
*forward propagation*. Hasilnya adalah prediksi model.

### Backward pass

Jika forward pass bergerak maju melalui jaringan, `loss.backward()` bergerak mundur untuk menghitung
**gradien** setiap parameter terhadap loss. Ini adalah algoritma **backpropagation**.

### Gradien

Gradien adalah kemiringan. Bayangkan loss sebagai tinggi sebuah bukit, dan kamu ingin turun sampai dasarnya, yaitu
loss nol. Dasar bukit ada di arah yang berlawanan dengan lereng yang menanjak. Optimizer menggeser parameter
agar gradiennya mengecil menuju nol. Itulah **gradient descent**. Jika gradien loss nol, loss pun mendekati nol.

PyTorch sudah mengimplementasikan matematika backpropagation dan gradient descent. Kita hanya menulis kode yang
memicunya, sehingga tidak perlu jago matematika untuk melatih model.

### Epoch

**Epoch** adalah satu putaran melalui seluruh data. Karena kita menetapkannya sendiri, epoch adalah hyperparameter.
Kita mulai dari 1 saja, lalu menambahnya nanti.

```python
epochs = 1

for epoch in range(epochs):
    ...
```

### Mode training

Model PyTorch punya dua mode:

- `model.train()`: mode training, mengatur semua parameter yang memerlukan gradien agar `requires_grad=True`.
  Ini mode bawaan.
- `model.eval()`: mode evaluasi, mematikan pelacakan gradien dan pengaturan lain yang hanya diperlukan saat training.
  Dipakai saat testing, dibahas nanti.

Jadi, di awal setiap epoch, panggil `model_0.train()`.

## Ingat dengan lagu

Untuk membantu mengingat, ada "lagu optimisasi PyTorch" tidak resmi. Intinya, pada waktu training: *forward pass,
hitung loss, optimizer zero grad, loss backward, optimizer step*. Pada waktu testing: *dengan `no_grad`,
forward pass, hitung loss*. Cari saja dengan kata kunci tersebut jika penasaran.

## Ringkasan

- Training loop: loop data, forward pass, hitung loss, `zero_grad`, `loss.backward()`, `optimizer.step()`.
- Backpropagation menghitung gradien, gradient descent menyesuaikan parameter.
- Epoch adalah satu putaran melalui seluruh data, dan merupakan hyperparameter.
- `model.train()` adalah mode bawaan. `model.eval()` dipakai untuk evaluasi.
