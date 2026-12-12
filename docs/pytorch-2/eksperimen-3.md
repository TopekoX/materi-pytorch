# Multi Run Tanpa Compile

## Learning objectives

- Menjalankan eksperimen 3.
- Merata-ratakan hasil beberapa run.

## Jalankan

Tiga run, masing-masing 5 epoch, dengan model baru di setiap run.

```python
NUM_RUNS = 3
NUM_EPOCHS = 5

# Tempat menampung hasil tiap run
non_compile_results_multiple_runs = []

for i in tqdm(range(NUM_RUNS)):
    print(f"[INFO] Run {i+1} of {NUM_RUNS} for non-compiled model")
    results = create_and_train_non_compiled_model(epochs=NUM_EPOCHS, disable_progress_bar=True)
    non_compile_results_multiple_runs.append(results)
```

- `range(NUM_RUNS)` menghasilkan 0, 1, 2. Karena itu yang dicetak `i+1`.
- `disable_progress_bar=True` supaya keluarannya tidak terlalu ramai. Hanya ringkasan tiap epoch yang tampil.

!!! note "Sekitar 20 menit"
    Satu run sekitar 7 menit di A100, jadi tiga run sekitar 20 menit. Cocok ditinggal jalan kaki sebentar.

## Rata-ratakan

```python
# Ubah tiap hasil menjadi DataFrame lalu gabungkan
non_compile_results_dfs = []
for result in non_compile_results_multiple_runs:
    result_df = pd.DataFrame(result)
    non_compile_results_dfs.append(result_df)
non_compile_results_multiple_runs_df = pd.concat(non_compile_results_dfs)

# Rata-rata antar run
non_compile_results_multiple_runs_df = non_compile_results_multiple_runs_df.groupby(non_compile_results_multiple_runs_df.index).mean()
non_compile_results_multiple_runs_df
```

Cara kerjanya:

1. `pd.concat` menumpuk tiga tabel menjadi satu tabel 15 baris. Nomor barisnya berulang: 0 sampai 4, sebanyak tiga kali.
2. `groupby(...index)` mengelompokkan baris yang nomornya sama, yaitu epoch yang sama dari tiga run.
3. `.mean()` menghitung rata-rata tiap kelompok, sehingga tersisa 5 baris.

Pada percobaan dengan A100, waktunya stabil: sekitar 70,5 detik per epoch *training* dan 7,5 detik per epoch *testing*.

## Ringkasan

- Gabungkan dengan `pd.concat`, lalu rata-ratakan dengan `groupby` pada index.
