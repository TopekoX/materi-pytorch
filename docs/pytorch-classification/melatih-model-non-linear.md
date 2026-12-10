# Melatih Model Non-Linear

## Learning objectives

- Melihat pengaruh learning rate dan ReLU di TensorFlow Playground.
- Melatih `model_3` dengan loss dan optimizer yang sama.
- Memperbaiki error bentuk (shape) dengan `squeeze()`.

## TensorFlow Playground

Di Playground, dengan dua hidden layer (lima neuron), learning rate 0.1, dan aktivasi diganti dari linear ke ReLU,
loss pada data latih dan uji turun mendekati nol dengan cepat. Dengan aktivasi linear, loss tidak turun.

Learning rate juga bisa dilihat pengaruhnya: makin kecil, makin lambat model belajar. Makin besar (dalam batas wajar), makin
cepat loss turun. Ini cara visual yang baik untuk memahami learning rate. Seperti kata pepatah di sini, tidak ada
yang lebih indah di dunia machine learning daripada melihat kurva loss turun.

Inti dari jaringan saraf tiruan: kombinasi besar fungsi linear (garis lurus) dan non-linear (bukan garis lurus) yang bisa
menemukan pola pada data. Ini berlaku juga untuk dataset dan model yang lebih besar.

## Loss function dan optimizer

Ini masalah klasifikasi biner (titik biru atau merah) dengan keluaran logit, jadi tetap `BCEWithLogitsLoss`.
Contoh masalah klasifikasi biner lain: email spam atau bukan, transaksi kartu kredit penipuan atau bukan, dan klaim
asuransi kecelakaan apakah pengaju salah atau tidak.

```python
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model_3.parameters(), lr=0.1)
```

## Training loop

```python
torch.manual_seed(42)
torch.cuda.manual_seed(42)

X_train, y_train = X_train.to(device), y_train.to(device)
X_test, y_test = X_test.to(device), y_test.to(device)

epochs = 1000

for epoch in range(epochs):
    ### Training
    model_3.train()

    # 1. Forward pass
    y_logits = model_3(X_train).squeeze()
    y_pred = torch.round(torch.sigmoid(y_logits))  # logit -> probabilitas -> label

    # 2. Hitung loss dan akurasi
    loss = loss_fn(y_logits, y_train)   # BCEWithLogitsLoss meminta logit
    acc = accuracy_fn(y_true=y_train, y_pred=y_pred)

    # 3. Zero grad
    optimizer.zero_grad()

    # 4. Backpropagation
    loss.backward()

    # 5. Optimizer step
    optimizer.step()

    ### Testing
    model_3.eval()
    with torch.inference_mode():
        test_logits = model_3(X_test).squeeze()
        test_pred = torch.round(torch.sigmoid(test_logits))
        test_loss = loss_fn(test_logits, y_test)
        test_acc = accuracy_fn(y_true=y_test, y_pred=test_pred)

    # Cetak setiap 100 epoch
    if epoch % 100 == 0:
        print(f"Epoch: {epoch} | Loss: {loss:.4f}, Accuracy: {acc:.2f}% | Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.2f}%")
```

Angka persis berbeda di tiap lingkungan karena sifat acak machine learning (SGD pun berarti *stochastic*, yaitu acak).
Arah perubahan yang penting: loss turun dan akurasi naik.

## Error bentuk yang umum

Jika `.squeeze()` dilupakan pada bagian testing, muncul error mirip:

```
ValueError: Target size (torch.Size([200])) must be the same as input size (torch.Size([200, 1]))
```

Ini masalah bentuk, salah satu masalah paling umum di deep learning. Logit uji berbentuk `[200, 1]`, sedangkan label
`[200]`. Perbaikannya: `squeeze()` untuk membuang dimensi tambahan. Saat debugging, cetak `.shape` dari kedua tensor.

Setelah diperbaiki, akurasi naik. Belum sempurna (idealnya mendekati 100% dan loss lebih rendah), tetapi modelnya jelas
lebih baik. Bedanya hanya dua ReLU: model kini punya kemampuan memakai garis lurus **dan** garis tidak lurus,
sehingga bisa menarik garis yang memisahkan lingkaran.

## Ringkasan

- Dengan ReLU di antara layer, loss turun dan akurasi naik pada data lingkaran.
- Loss dan optimizer sama seperti sebelumnya: `BCEWithLogitsLoss` dan SGD dengan lr 0.1.
- Error `Target size must be the same as input size` biasanya berarti lupa `squeeze()`.
