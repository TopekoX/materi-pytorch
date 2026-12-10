# Melatih CNN

## Learning objectives

- Melatih `model_2` (CNN) memakai `train_step` dan `test_step`.
- Mematikan pencetakan bentuk di `forward` sebelum training.
- Mendapatkan dictionary hasil `model_2` dan membandingkannya dengan baseline.

Berkat fungsi yang sudah dibuat, kita tidak perlu menulis ulang seluruh training loop dan testing loop.

## Kodenya

```python
torch.manual_seed(42)
torch.cuda.manual_seed(42)  # agar eksperimen di CUDA sereproduksibel mungkin

# Ukur waktu
train_time_start_model_2 = timer()

# Training dan testing, tiga epoch agar eksperimen singkat
epochs = 3
for epoch in tqdm(range(epochs)):
    print(f"Epoch: {epoch}\n---------")
    train_step(model=model_2,
               data_loader=train_dataloader,
               loss_fn=loss_fn,
               optimizer=optimizer,
               accuracy_fn=accuracy_fn,
               device=device)
    test_step(model=model_2,
              data_loader=test_dataloader,
              loss_fn=loss_fn,
              accuracy_fn=accuracy_fn,
              device=device)

train_time_end_model_2 = timer()
total_train_time_model_2 = print_train_time(start=train_time_start_model_2,
                                            end=train_time_end_model_2,
                                            device=device)
```

Kita mengukur waktu karena model dibandingkan bukan hanya dari metrik evaluasi, tetapi juga dari lama training. Tidak ada gunanya
model yang sangat bagus tetapi butuh waktu sepuluh kali lebih lama (walau bergantung pada masalahnya). Umumnya model yang lebih baik butuh
waktu training lebih lama, meski tidak selalu.

!!! warning "Matikan pencetakan bentuk"
    Jika `print(x.shape)` di dalam `forward` belum dikomentari, setiap forward pass akan mencetak bentuk. Dengan ribuan batch, outputnya
    sangat banyak (di Colab, output dipotong menjadi sekitar 5000 baris terakhir) dan sel jadi lama berjalan. Hentikan sel,
    beri komentar pada baris `print`, jalankan ulang sel definisi model dan instance-nya, lalu jalankan training lagi.

## Hasil

Pada percobaan di sini, akurasi uji meningkat tiap epoch, dengan waktu per epoch sekitar belasan detik di GPU. Hasil akhirnya
berkisar sekitar **88%** setelah tiga epoch, sedikit di atas baseline. Angka dan waktunya bisa berbeda di perangkatmu, tergantung GPU
(percobaan ini memakai Tesla P100). Jika waktunya sepuluh kali lebih lama, atau metriknya berbeda jauh, periksa kembali kodemu.

## Dictionary hasil

```python
model_2_results = eval_model(model=model_2,
                             data_loader=test_dataloader,
                             loss_fn=loss_fn,
                             accuracy_fn=accuracy_fn,
                             device=device)
model_2_results
```

Hasilnya dictionary berisi `model_name` (`'FashionMNISTModelV2'`), `model_loss`, dan `model_acc`. Akurasinya sekitar 88%, mengalahkan
baseline `model_0_results` (sekitar 83%). CNN terbukti berguna di sini. Berikutnya kita bandingkan hasil semua model.

## Ringkasan

- `train_step` dan `test_step` membuat melatih CNN hanya beberapa baris.
- Matikan `print` bentuk di `forward` sebelum training.
- CNN (`model_2`) mengalahkan baseline dari sisi akurasi, dengan waktu training yang lebih lama.
