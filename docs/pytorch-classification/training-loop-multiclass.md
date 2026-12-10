# Training Loop Multiclass

## Learning objectives

- Menulis training dan testing loop untuk model multiclass.
- Mengenali dan memperbaiki error tipe data (`dtype`) dan bentuk (shape).
- Memahami mengapa label `CrossEntropyLoss` harus bertipe `torch.long`.

Langkahnya sama dengan loop sebelumnya. Bedanya: logit diubah dengan **softmax** lalu **argmax**, dan loss-nya
`CrossEntropyLoss`.

## Kodenya

```python
torch.manual_seed(42)
torch.cuda.manual_seed(42)

epochs = 100

# Pindahkan data ke device target
X_blob_train, y_blob_train = X_blob_train.to(device), y_blob_train.to(device)
X_blob_test, y_blob_test = X_blob_test.to(device), y_blob_test.to(device)

for epoch in range(epochs):
    ### Training
    model_4.train()

    # 1. Forward pass
    y_logits = model_4(X_blob_train)
    y_pred = torch.softmax(y_logits, dim=1).argmax(dim=1)

    # 2. Loss dan akurasi
    loss = loss_fn(y_logits, y_blob_train)   # CrossEntropyLoss meminta logit
    acc = accuracy_fn(y_true=y_blob_train, y_pred=y_pred)

    # 3. Zero grad
    optimizer.zero_grad()

    # 4. Backpropagation
    loss.backward()

    # 5. Optimizer step
    optimizer.step()

    ### Testing
    model_4.eval()
    with torch.inference_mode():
        test_logits = model_4(X_blob_test)
        test_pred = torch.softmax(test_logits, dim=1).argmax(dim=1)

        test_loss = loss_fn(test_logits, y_blob_test)
        test_acc = accuracy_fn(y_true=y_blob_test, y_pred=test_pred)

    # Cetak setiap 10 epoch
    if epoch % 10 == 0:
        print(f"Epoch: {epoch} | Loss: {loss:.4f}, Acc: {acc:.2f}% | Test loss: {test_loss:.4f}, Test acc: {test_acc:.2f}%")
```

Catatan:

- `model.eval()` mematikan hal-hal yang tidak dibutuhkan saat evaluasi, seperti *dropout* dan *batch norm*
  (lihat dokumentasi `torch.nn` untuk kedua layer itu). `inference_mode()` mematikan pelacakan gradien agar kode
  secepat mungkin, karena saat membuat prediksi kita hanya memakai parameter yang sudah dipelajari.
- Trik: `argmax` langsung pada logit sebenarnya memberi hasil serupa, karena softmax tidak mengubah urutan nilai.
  Softmax tetap dipakai di sini karena lazim terlihat di praktik.
- `CrossEntropyLoss` menerima logit (bukan probabilitas), lalu membandingkannya dengan label kelas.
- Nilai loss dan akurasi tiap epoch bisa berbeda di lingkunganmu. Yang penting: loss turun dan akurasi naik.

## Dua error yang umum

Di sini kita bertemu dua masalah paling umum di deep learning: tipe data dan bentuk.

### 1. Error tipe data

```text
RuntimeError: "nll_loss_forward_reduce_cuda_kernel_2d_index" not implemented for 'Float'
```

Pesan panjang itu memuat kata `Float`. Setiap kali error menyebut `float` atau `int`, curigai tipe data salah. Penyebabnya
ada di bagian pembuatan data: label `y_blob` awalnya diubah menjadi `float`, yang biasanya tidak masalah di PyTorch, tetapi
tidak untuk `CrossEntropyLoss`. Labelnya harus **indeks kelas bertipe bilangan bulat**: `torch.LongTensor` (integer
64-bit bertanda). Perbaikannya:

```python
y_blob = torch.from_numpy(y_blob).type(torch.LongTensor)
```

Petunjuk ada di dokumentasi `CrossEntropyLoss`: performanya lebih baik jika target berisi indeks kelas, dan contoh kodenya
memakai `dtype=torch.long`. Sering kali jawabannya ada tetapi agak terkubur. Jika ragu, jalankan kodenya, baca error, cari,
dan coba lagi.

Setelah mengubah kode pembuatan data, jalankan ulang semua sel dari sana. (Karena itu sub-bab "Data Multiclass" memakai
`LongTensor` sejak awal.)

### 2. Error bentuk

```text
ValueError: Expected input batch_size (200) to match target batch_size (800)
```

Ukuran 200 (data uji) bercampur dengan 800 (data latih). Cetak `.shape` dari `test_logits` dan `y_blob_test` untuk
menyelidikinya. Penyebabnya di sini: variabel label uji tertimpa oleh nilai lain, dan ada variabel yang salah ketik
(`test_preds` dan `test_pred`). Setelah memperbaiki kode, tetapkan ulang variabelnya dari sel pembuatan data.

## Hasil

Loss turun dan akurasi naik pada training dan testing, jadi model multiclass kita belajar. Pemecahan masalah dilakukan
dengan eksperimen: jalankan kode, lihat error, cari di internet atau dokumentasi, lalu coba lagi. Evaluasi visual ada di
sub-bab berikutnya.

## Ringkasan

- Forward pass: logit, lalu `softmax`, lalu `argmax`. Loss memakai logit.
- Label `CrossEntropyLoss` harus `torch.long`.
- Error `dtype` dan shape sangat umum. Selidiki dengan `.dtype`, `.shape`, dan `.device`.
