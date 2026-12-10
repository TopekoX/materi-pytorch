# Melatih Model V1

## Learning objectives

- Melatih `model_1` selama 1000 epoch dengan loss dan optimizer yang sama.
- Mendiagnosis model yang masih belum belajar.
- Menguji apakah model bisa belajar pada data garis lurus.

Kita sudah punya `model_1`. Sekarang loss function dan optimizer-nya, lalu training loop. Hampir semuanya sudah
pernah dikerjakan, jadi tinggal dijalankan.

## Mengapa lebih besar bisa lebih baik

Lebih banyak neuron, lebih banyak hidden unit, dan lebih banyak layer berarti lebih banyak angka yang bisa disesuaikan
optimizer. Dibandingkan `model_0`, `model_1` memiliki jauh lebih banyak parameter, sehingga lebih banyak kesempatan untuk
mempelajari pola pada data.

## Loss function dan optimizer

```python
loss_fn = nn.BCEWithLogitsLoss()

# Optimizer yang sama (SGD), tetapi parameternya dari model baru
optimizer = torch.optim.SGD(params=model_1.parameters(),
                            lr=0.1)
```

Learning rate tetap 0.1 agar sebanyak mungkin hal sama seperti sebelumnya. (Mungkin saja 0.1 terlalu besar, tetapi
kita pertahankan dulu.)

## Training loop

```python
torch.manual_seed(42)
torch.cuda.manual_seed(42)

epochs = 1000

X_train, y_train = X_train.to(device), y_train.to(device)
X_test, y_test = X_test.to(device), y_test.to(device)

for epoch in range(epochs):
    ### Training
    model_1.train()

    # 1. Forward pass: logit -> probabilitas -> label
    y_logits = model_1(X_train).squeeze()
    y_pred = torch.round(torch.sigmoid(y_logits))

    # 2. Hitung loss dan akurasi
    loss = loss_fn(y_logits, y_train)   # BCEWithLogitsLoss meminta logit
    acc = accuracy_fn(y_true=y_train, y_pred=y_pred)

    # 3. Nolkan gradien
    optimizer.zero_grad()

    # 4. Backpropagation
    loss.backward()

    # 5. Langkah optimizer
    optimizer.step()

    ### Testing
    model_1.eval()
    with torch.inference_mode():
        test_logits = model_1(X_test).squeeze()
        test_pred = torch.round(torch.sigmoid(test_logits))
        test_loss = loss_fn(test_logits, y_test)
        test_acc = accuracy_fn(y_true=y_test, y_pred=test_pred)

    # Cetak setiap 100 epoch
    if epoch % 100 == 0:
        print(f"Epoch: {epoch} | Loss: {loss:.5f}, Acc: {acc:.2f}% | Test loss: {test_loss:.5f}, Test acc: {test_acc:.2f}%")
```

Isinya sama dengan training loop sebelumnya. Perbedaannya hanya `model_1`, `epochs = 1000`, dan pencetakan setiap
100 epoch.

Penting diingat:

- `squeeze()` diperlukan untuk membuang satu dimensi tambahan. Silakan coba tanpa `squeeze()` untuk melihat errornya.
- Karena memakai `BCEWithLogitsLoss`, input loss adalah **logit**, bukan hasil `y_pred`.
- Urutan argumen akurasi kita adalah `y_true` dulu, baru `y_pred`, kebalikan dari loss function PyTorch.
- Angka persis di layarmu bisa berbeda karena keacakan di machine learning. Yang penting arah perubahannya.

## Hasilnya

Setelah 1000 epoch, dengan satu layer tambahan dan hidden unit lebih banyak, akurasinya **tetap sekitar 50%**. Model masih
seperti melempar koin. Tampilkan decision boundary-nya:

```python
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.title("Train")
plot_decision_boundary(model_1, X_train, y_train)
plt.subplot(1, 2, 2)
plt.title("Test")
plot_decision_boundary(model_1, X_test, y_test)
```

Model masih menarik **garis lurus** untuk memisahkan data melingkar. Penyebabnya: modelnya tersusun dari layer linear,
sedangkan datanya non-linear. Menambah layer dan hidden unit saja tidak mengubah kenyataan itu.

Ini bisa menjengkelkan ketika melatih model yang tidak berhasil. Jadi mari pastikan dulu bahwa model ini
**benar-benar bisa belajar sesuatu**.

## Tantangan

Model ini mirip model regresi di bab sebelumnya, yang hanya berbeda dalam jumlah layer. Jika model yang menyerupai
itu bisa belajar garis lurus, apakah `model_1` juga bisa? Buat ulang dataset garis lurus dari bab sebelumnya, lalu coba
latih model ini di atasnya. Itu dikerjakan di sub-bab berikutnya.

## Ringkasan

- `model_1` dilatih 1000 epoch dengan `BCEWithLogitsLoss` dan SGD (lr 0.1), tetapi akurasinya tetap sekitar 50%.
- Decision boundary masih berupa garis lurus, karena model hanya berisi layer linear sedangkan data melingkar.
- Langkah pemeriksaan berikutnya: pastikan model bisa belajar pada data yang memang linear.
