# Training Loop Klasifikasi

## Learning objectives

- Menulis training dan testing loop untuk model klasifikasi.
- Memahami perbedaan `BCELoss` dan `BCEWithLogitsLoss` pada input loss.
- Menghitung loss dan akurasi sekaligus saat training.

Langkah training loop sama seperti di bab sebelumnya: forward pass, hitung loss, `zero_grad`, `loss.backward()`,
`optimizer.step()`. Bedanya ada di forward pass dan input ke loss function, karena keluaran modelnya logit.

## Reproducibility

Selain `torch.manual_seed`, ada seed khusus untuk operasi di GPU, yaitu `torch.cuda.manual_seed`. Keduanya
dipakai agar angka sebisa mungkin bisa diulang. Meski begitu, angka persis di layarmu mungkin sedikit berbeda dari yang
di sini. Arah perubahan lebih penting daripada angka yang sama persis.

## Kodenya

```python
torch.manual_seed(42)
torch.cuda.manual_seed(42)

epochs = 100

# Pindahkan data ke device target
X_train, y_train = X_train.to(device), y_train.to(device)
X_test, y_test = X_test.to(device), y_test.to(device)

for epoch in range(epochs):
    ### Training
    model_0.train()

    # 1. Forward pass: logit -> probabilitas -> label
    y_logits = model_0(X_train).squeeze()
    y_pred = torch.round(torch.sigmoid(y_logits))

    # 2. Hitung loss dan akurasi
    loss = loss_fn(y_logits, y_train)   # BCEWithLogitsLoss meminta logit
    acc = accuracy_fn(y_true=y_train,
                      y_pred=y_pred)

    # 3. Nolkan gradien optimizer
    optimizer.zero_grad()

    # 4. Backpropagation
    loss.backward()

    # 5. Langkah optimizer (gradient descent)
    optimizer.step()

    ### Testing
    model_0.eval()
    with torch.inference_mode():
        # 1. Forward pass
        test_logits = model_0(X_test).squeeze()
        test_pred = torch.round(torch.sigmoid(test_logits))

        # 2. Hitung test loss dan akurasi
        test_loss = loss_fn(test_logits, y_test)
        test_acc = accuracy_fn(y_true=y_test,
                               y_pred=test_pred)

    # Cetak setiap 10 epoch
    if epoch % 10 == 0:
        print(f"Epoch: {epoch} | Loss: {loss:.5f}, Acc: {acc:.2f}% | Test loss: {test_loss:.5f}, Test acc: {test_acc:.2f}%")
```

Bagian yang berbeda dari bab sebelumnya:

- `squeeze()` membuang dimensi tambahan dari keluaran model (`[800, 1]` menjadi `[800]`) agar bentuknya sama dengan label.
- Pada forward pass kita membuat **logit**, lalu ke probabilitas dengan `torch.sigmoid`, lalu ke label dengan `torch.round`.
  Bisa dilakukan sekaligus, tetapi kita pisah agar jelas.
- Menghitung **akurasi** di samping loss. Akurasi cukup fungsi Python biasa yang kita masukkan ke loop, sama seperti loss
  function di belakang layar. Menampilkan beberapa metrik sekaligus membantu.

## Urutan argumen

- Loss function PyTorch: **prediksi dulu, baru label** (`loss_fn(y_logits, y_train)`). Urutannya penting.
- Fungsi akurasi buatan kita: `y_true` dulu, baru `y_pred`. Urutan ini mengikuti `accuracy_score` di Scikit-Learn.

## `BCELoss` vs `BCEWithLogitsLoss`

| Loss | Input yang diminta |
| --- | --- |
| `nn.BCEWithLogitsLoss` | **Logit** mentah dari model |
| `nn.BCELoss` | **Probabilitas prediksi**, jadi logit harus dilewatkan `torch.sigmoid` lebih dulu |

Jadi jika memakai `nn.BCELoss`, kodenya menjadi `loss_fn(torch.sigmoid(y_logits), y_train)`. Jika kamu menemukan
kode PyTorch yang memanggil `torch.sigmoid` sebelum loss, atau mendapat error karena input ke loss tidak sesuai harapan,
periksa dulu jenis loss yang dipakai. Kita tetap memakai `BCEWithLogitsLoss` karena lebih stabil secara numerik.

Untuk testing: `model.eval()` mematikan pengaturan yang tidak dibutuhkan saat evaluasi, dan `inference_mode()`
mematikan pelacakan gradien.

## Cek GPU

Jika notebook terputus, jalankan ulang sel-sel di atas dengan **Run before**. Pengaturan runtime GPU biasanya tersimpan
bersama notebook. Untuk memeriksanya, jalankan `device` dan `!nvidia-smi`. Hasil `nvidia-smi` bergantung pada lingkunganmu.

Sub-bab berikutnya menjalankan loop ini dan melihat apa yang terjadi.

## Ringkasan

- Forward pass menghasilkan logit, lalu probabilitas (`torch.sigmoid`), lalu label (`torch.round`).
- `BCEWithLogitsLoss` meminta logit, `BCELoss` meminta probabilitas.
- Hitung loss dan akurasi bersamaan, lalu cetak setiap 10 epoch.
- Loss function PyTorch memakai urutan prediksi lalu label.
