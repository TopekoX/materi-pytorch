# Training Loop

## Learning objectives

- Menulis training loop PyTorch lengkap dengan lima langkah intinya.
- Memahami cara kerja gradient descent lewat kurva loss dan learning rate.
- Memahami mengapa gradien perlu dinolkan di setiap epoch.

Sub-bab sebelumnya menjelaskan langkah-langkah training. Sekarang kita menuliskannya sebagai kode. Model yang dilatih
adalah `model_0`, dengan `loss_fn` dan `optimizer` yang sudah dibuat.

## Kodenya

Kita mulai dengan satu epoch dulu:

```python
torch.manual_seed(42)  # supaya hasilnya sebisa mungkin bisa diulang

epochs = 1

for epoch in range(epochs):
    # Mode training (bawaan)
    model_0.train()

    # 1. Forward pass pada data latih
    y_pred = model_0(X_train)

    # 2. Hitung loss (prediksi dulu, baru label)
    loss = loss_fn(y_pred, y_train)

    # 3. Nolkan gradien optimizer
    optimizer.zero_grad()

    # 4. Backpropagation terhadap loss
    loss.backward()

    # 5. Langkah optimizer (gradient descent)
    optimizer.step()
```

Urutan argumen loss function mengikuti dokumentasi: *input* (prediksi) dulu, baru *target* (label). Untuk MAE, urutan ini
tidak mengubah hasil, tetapi mengikuti dokumentasi adalah kebiasaan yang baik.

Perhatikan bahwa kita melatih dengan `X_train`. Data uji tidak disentuh, karena model belajar dari data latih
dan baru dievaluasi dengan data uji.

## Mengapa gradien dinolkan?

Pada `optimizer.step()`, optimizer menghitung perubahan parameter berdasarkan hasil backpropagation. Secara bawaan,
gradien yang dihitung **menumpuk** (*accumulate*) dari satu iterasi ke iterasi berikutnya. Jika tidak dinolkan,
perubahan dari epoch pertama akan terus bertambah di epoch kedua, ketiga, dan seterusnya. Karena setiap iterasi
harus mulai dari awal, kita panggil `optimizer.zero_grad()` di setiap putaran.

Urutan yang lazim: forward pass dan loss lebih dulu (loss tidak bisa dihitung sebelum forward pass), lalu `zero_grad`,
`loss.backward()`, dan terakhir `optimizer.step()` setelah backpropagation.

## Mengapa gradien dilacak?

Ingat `requires_grad=True`. PyTorch membuat semacam kurva loss untuk setiap parameter, secara matematis di balik layar
lewat mekanisme `torch.autograd`. Pada model dengan dua parameter, kurva loss mudah digambar. Pada model dengan jutaan
parameter, mustahil dilihat, tetapi PyTorch tetap menanganinya.

Kurva loss berbentuk seperti lembah. Sumbu mendatar adalah nilai parameter (misalnya `weight`) dan sumbu tegak
adalah loss. Titik terendah lembah adalah loss minimum.

- **Gradien** adalah kemiringan kurva di posisi sekarang. Jika curam, kita berada jauh dari dasar.
- **Backpropagation** (`loss.backward()`) menghitung gradien loss terhadap setiap parameter dengan bergerak mundur
  melalui jaringan.
- **Gradient descent** (`optimizer.step()`) menggeser parameter ke arah yang **berlawanan** dengan gradien, menuju
  titik tempat gradiennya nol. Jika gradiennya nol, loss pun minimum.

### Learning rate

Learning rate menentukan besar langkah setiap kali parameter digeser. Analogi koin di belakang sofa: saat tanganmu
jauh dari koin, kamu bergerak dengan langkah besar. Makin dekat, langkahnya makin kecil.

- Langkah **terlalu besar**: kamu melewati dasar lembah dan tidak pernah berhenti di titik terendah.
- Langkah **terlalu kecil**: kamu butuh waktu sangat lama untuk sampai.

Titik terendah itu disebut **konvergensi** (*convergence*). Ada juga teknik *learning rate scheduling*, yaitu
mulai dengan langkah besar lalu memperkecilnya seiring mendekati dasar. Itu bahan untuk dipelajari sendiri.

## Ringkasan

- Training loop: `model.train()`, forward pass, hitung loss, `zero_grad()`, `loss.backward()`, `optimizer.step()`.
- Gradien dinolkan setiap iterasi karena bawaannya menumpuk.
- Backpropagation menghitung gradien, gradient descent menggeser parameter ke arah yang menurunkan loss.
- Learning rate yang terlalu besar atau terlalu kecil sama-sama bermasalah. Konvergensi adalah titik terendah kurva loss.
