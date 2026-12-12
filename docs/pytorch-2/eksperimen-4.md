# Multi Run Compile

## Learning objectives

- Menjalankan eksperimen 4.
- Memahami perlunya *warm up* sebelum model dipakai.

## Jalankan

Perhatikan: `create_compiled_model()` berada **di luar** loop.

```python
# Compile sekali saja
compiled_model = create_compiled_model()

compiled_results_multiple_runs = []

for i in tqdm(range(NUM_RUNS)):
    print(f"[INFO] Run {i+1} of {NUM_RUNS} for compiled model")
    results = train_compiled_model(model=compiled_model, epochs=NUM_EPOCHS, disable_progress_bar=True)
    compiled_results_multiple_runs.append(results)
```

Karena model yang sama dipakai terus, bobot di run kedua dan ketiga melanjutkan hasil run sebelumnya. Itu sebabnya loss-nya lebih kecil. Yang kita bandingkan hanya **waktunya**.

## Rata-ratakan

```python
compile_results_dfs = []
for result in compiled_results_multiple_runs:
    result_df = pd.DataFrame(result)
    compile_results_dfs.append(result_df)
compile_results_multiple_runs_df = pd.concat(compile_results_dfs)

compile_results_multiple_runs_df = compile_results_multiple_runs_df.groupby(compile_results_multiple_runs_df.index).mean()
compile_results_multiple_runs_df
```

## Yang terlihat

Pada percobaan dengan A100:

- hanya **epoch pertama pada run pertama** yang lambat, sekitar 77 detik,
- semua epoch sesudahnya sekitar 64 detik, dibanding 70,5 detik tanpa compile.

Singkatnya, sekitar 10% lebih lama di epoch pertama, lalu sekitar 10% lebih cepat seterusnya.

!!! tip "Warm up saat deployment"
    Sebelum compiled model melayani prediksi sungguhan, jalankan dulu beberapa kali dengan data contoh (*dummy data*).
    Tujuannya supaya optimasi sudah selesai saat pengguna pertama datang.

## Ringkasan

- Compile di luar loop, biaya optimasi hanya dibayar sekali.
- Panaskan model sebelum dipakai untuk *inference*.
