# Dengan Compile

## Learning objectives

- Menjalankan eksperimen 2: single run dengan `torch.compile()`.
- Menghindari dua kesalahan yang mudah terjadi.

## Jalankan

Pengaturannya sama persis dengan eksperimen 1, ditambah satu langkah compile. Modelnya dibuat **baru**, supaya tidak meneruskan hasil latihan sebelumnya.

```python
# Buat model baru
model, transforms = create_model()
model.to(device)

# Loss function dan optimizer
loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(),
                             lr=LEARNING_RATE)

# Compile model dan ukur waktunya
compile_start_time = time.time()

### Baru di PyTorch 2.x ###
compiled_model = torch.compile(model)
###########################

compile_end_time = time.time()
compile_time = compile_end_time - compile_start_time
print(f"Time to compile: {compile_time} | Note: The first time you compile your model, the first few epochs will be slower than subsequent runs.")

# Latih compiled model
single_run_compile_results = train(model=compiled_model,
                                   train_dataloader=train_dataloader,
                                   test_dataloader=test_dataloader,
                                   loss_fn=loss_fn,
                                   optimizer=optimizer,
                                   epochs=NUM_EPOCHS,
                                   device=device)
```

Baris `torch.compile(model)` selesai sangat cepat, hanya beberapa milidetik. Optimasi yang sebenarnya terjadi **saat epoch pertama berjalan**,
karena PyTorch harus melihat dulu perhitungan apa yang dilakukan.

## Dua kesalahan yang mudah terjadi

!!! bug "Error: found two different devices"
    Model dan data berada di device berbeda. Pastikan compiled model berasal dari model yang sudah dipindah ke GPU
    (atau panggil `compiled_model.to(device)`).

!!! bug "Kode jalan, tetapi akurasi tidak naik"
    Penyebabnya bisa **salah satu huruf** pada nama variabel. Misalnya hasil compile disimpan sebagai `compile_model`, tetapi yang dilatih `compiled_model`
    yang tersisa dari sel sebelumnya. Kode tetap jalan tanpa error, padahal optimizer mengatur parameter model yang lain.

    Kalau loss dan akurasi tidak bergerak, periksa nama variabel dan pastikan model yang dilatih sama dengan model milik optimizer.

## Yang terlihat

Pada percobaan dengan A100, epoch pertama terasa **lebih lama**, sedangkan epoch berikutnya sekitar 63 sampai 64 detik, kira-kira 10% lebih cepat daripada tanpa compile.
Epoch *testing* setelah yang pertama juga sedikit lebih cepat. Angkamu akan berbeda.

## Ringkasan

- `torch.compile()` cepat dipanggil, biaya optimasinya dibayar di epoch pertama.
- Periksa device dan nama variabel.
