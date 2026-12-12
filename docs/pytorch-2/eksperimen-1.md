# Tanpa Compile

## Learning objectives

- Menjalankan eksperimen 1: single run tanpa `torch.compile()`.

## Pengaturan

Eksperimen 1 adalah *training* seperti sebelum PyTorch 2.0: ResNet50, CIFAR10, 5 epoch, *batch size* 128, gambar 224.

```python
# Jumlah epoch
NUM_EPOCHS = 5

# Learning rate, sama untuk semua eksperimen
LEARNING_RATE = 0.003
```

*Learning rate* 0.003 cukup baik di percobaan ini. Boleh dicoba nilai lain, tetapi **jaga semua pengaturan tetap sama** antar eksperimen.
Itulah syarat supaya perbandingannya adil.

## Jalankan

```python
# Buat model
model, transforms = create_model()
model.to(device)

# Loss function dan optimizer
loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(),
                             lr=LEARNING_RATE)

# Latih dan catat hasilnya
single_run_no_compile_results = train(model=model,
                                      train_dataloader=train_dataloader,
                                      test_dataloader=test_dataloader,
                                      loss_fn=loss_fn,
                                      optimizer=optimizer,
                                      epochs=NUM_EPOCHS,
                                      device=device)
```

`CrossEntropyLoss` dipakai karena ini klasifikasi **multiclass** (10 kelas). Untuk klasifikasi biner biasanya *binary cross entropy*.

!!! note "Butuh waktu"
    Dengan A100, *training* ini memakan waktu sekitar 7 menit. Di GPU lain bisa jauh lebih lama.

## Yang terlihat

Angka loss, akurasi, dan waktu berbeda di tiap mesin. Pada percobaan dengan A100:

- satu epoch *training* sekitar 70 sampai 75 detik, dan epoch pertama biasanya paling lama karena ada persiapan data,
- satu epoch *testing* sekitar 7 sampai 8 detik, jauh lebih cepat karena datanya lebih sedikit dan tidak menghitung gradien,
- akurasi test di akhir sekitar 87%.

## Latihan

Jalankan sendiri dan catat waktu epoch di GPU milikmu.

## Ringkasan

- Eksperimen 1 menjadi patokan (*baseline*) untuk dibandingkan.
