# Menyimpan Hasil

## Learning objectives

- Menyimpan hasil eksperimen ke file CSV.

## Kenapa disimpan?

Hasil kecepatan **sangat bergantung pada perangkat keras**. Dengan menyimpan hasil beserta nama GPU di nama file, hasil dari mesin berbeda bisa dibandingkan nanti.

## Kode

```python
import os

pytorch_2_results_dir = "pytorch_2_results"
pytorch_2_single_run_results_dir = f"{pytorch_2_results_dir}/single_run_results"
os.makedirs(pytorch_2_single_run_results_dir, exist_ok=True)

# Nama file
save_name_for_non_compiled_results = f"single_run_non_compiled_results_{DATASET_NAME}_{MODEL_NAME}_{GPU_NAME}.csv"
save_name_for_compiled_results = f"single_run_compiled_results_{DATASET_NAME}_{MODEL_NAME}_{GPU_NAME}.csv"

# Path lengkap
single_run_no_compile_save_path = f"{pytorch_2_single_run_results_dir}/{save_name_for_non_compiled_results}"
single_run_compile_save_path = f"{pytorch_2_single_run_results_dir}/{save_name_for_compiled_results}"
print(f"[INFO] Saving non-compiled experiment 1 results to: {single_run_no_compile_save_path}")
print(f"[INFO] Saving compiled experiment 2 results to: {single_run_compile_save_path}")

# Simpan
single_run_no_compile_results_df.to_csv(single_run_no_compile_save_path)
single_run_compile_results_df.to_csv(single_run_compile_save_path)
```

`to_csv()` menyimpan DataFrame menjadi file **CSV**, teks berisi tabel yang dipisahkan koma.

## Latihan

Latih kedua model lebih lama, misalnya 25 epoch, lalu lihat apakah compiled model unggul.

## Ringkasan

- Simpan hasil sebagai CSV dan cantumkan nama GPU di nama file.
