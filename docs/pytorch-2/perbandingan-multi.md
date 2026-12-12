# Membandingkan Multi Run

## Learning objectives

- Membandingkan eksperimen 3 dan 4.
- Menyimpan hasil multi run.

## Grafik

Pakai fungsi yang sama, kali ini dengan `multi_runs=True`:

```python
os.makedirs("pytorch_2_results/figures", exist_ok=True)

save_path_multi_run = f"pytorch_2_results/figures/multi_run_{GPU_NAME}_{MODEL_NAME}_{DATASET_NAME}_{IMAGE_SIZE}_train_epoch_time.png"

plot_mean_epoch_times(non_compiled_results=non_compile_results_multiple_runs_df,
                      compiled_results=compile_results_multiple_runs_df,
                      multi_runs=True,
                      num_runs=NUM_RUNS,
                      save_path=save_path_multi_run,
                      save=True)
```

## Hasil

Pada percobaan dengan A100:

| | Compiled dibanding tanpa compile |
| --- | --- |
| Epoch *training* | sekitar 5,3% lebih cepat |
| Epoch *testing* | sedikit lebih lambat |

Waktu *testing* yang tidak membaik belum jelas sebabnya. Mungkin masih bisa dioptimalkan, misalnya dengan `inference_mode`.
Untungnya waktu paling banyak habis di *training*, jadi di situlah penghematan paling berarti.

Kesimpulannya: **`torch.compile()` memang mempercepat epoch, asalkan *training*-nya cukup panjang untuk menutup biaya di awal.**

## Simpan hasil

```python
pytorch_2_multi_run_results_dir = f"{pytorch_2_results_dir}/multi_run_results"
os.makedirs(pytorch_2_multi_run_results_dir, exist_ok=True)

save_name_for_non_compiled_results = f"multi_run_non_compiled_results_{DATASET_NAME}_{MODEL_NAME}_{GPU_NAME}.csv"
save_name_for_compiled_results = f"multi_run_compiled_results_{DATASET_NAME}_{MODEL_NAME}_{GPU_NAME}.csv"

non_compile_results_multiple_runs_df.to_csv(f"{pytorch_2_multi_run_results_dir}/{save_name_for_non_compiled_results}")
compile_results_multiple_runs_df.to_csv(f"{pytorch_2_multi_run_results_dir}/{save_name_for_compiled_results}")
```

## Ringkasan

- Pada multi run, compiled model unggul di waktu *training*.
