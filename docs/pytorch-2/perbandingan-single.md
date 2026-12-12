# Membandingkan Single Run

## Learning objectives

- Mengubah hasil eksperimen menjadi DataFrame.
- Membuat grafik rata-rata waktu per epoch.

## Jadikan DataFrame

Hasil `train()` berbentuk dictionary. Ubah menjadi **DataFrame** (tabel) dengan pandas:

```python
import pandas as pd

single_run_no_compile_results_df = pd.DataFrame(single_run_no_compile_results)
single_run_compile_results_df = pd.DataFrame(single_run_compile_results)

single_run_no_compile_results_df.head()
```

Tabelnya berisi 5 baris, satu per epoch.

## Fungsi grafik

Fungsi ini dipakai dua kali, untuk single run dan multi run:

```python
import matplotlib.pyplot as plt
import numpy as np

DATASET_NAME = "CIFAR10"
MODEL_NAME = "ResNet50"

def plot_mean_epoch_times(non_compiled_results: pd.DataFrame,
                          compiled_results: pd.DataFrame,
                          multi_runs: bool=False,
                          num_runs: int=0,
                          save: bool=False,
                          save_path: str="",
                          dataset_name: str=DATASET_NAME,
                          model_name: str=MODEL_NAME,
                          num_epochs: int=NUM_EPOCHS,
                          image_size: int=IMAGE_SIZE,
                          batch_size: int=BATCH_SIZE):

    # Rata-rata waktu tanpa compile
    mean_train_epoch_time = non_compiled_results.train_epoch_time.mean()
    mean_test_epoch_time = non_compiled_results.test_epoch_time.mean()
    mean_results = [mean_train_epoch_time, mean_test_epoch_time]

    # Rata-rata waktu dengan compile
    mean_compile_train_epoch_time = compiled_results.train_epoch_time.mean()
    mean_compile_test_epoch_time = compiled_results.test_epoch_time.mean()
    mean_compile_results = [mean_compile_train_epoch_time, mean_compile_test_epoch_time]

    # Selisih dalam persen
    train_epoch_time_diff = mean_compile_train_epoch_time - mean_train_epoch_time
    train_epoch_time_diff_percent = (train_epoch_time_diff / mean_train_epoch_time) * 100

    test_epoch_time_diff = mean_compile_test_epoch_time - mean_test_epoch_time
    test_epoch_time_diff_percent = (test_epoch_time_diff / mean_test_epoch_time) * 100

    print(f"Mean train epoch time difference: {round(train_epoch_time_diff_percent, 3)}% (negative means faster)")
    print(f"Mean test epoch time difference: {round(test_epoch_time_diff_percent, 3)}% (negative means faster)")

    # Grafik batang
    plt.figure(figsize=(10, 7))
    width = 0.3
    x_indicies = np.arange(len(mean_results))

    plt.bar(x=x_indicies, height=mean_results, width=width, label="non_compiled_results")
    plt.bar(x=x_indicies + width, height=mean_compile_results, width=width, label="compiled_results")
    plt.xticks(x_indicies + width / 2, ("Train Epoch", "Test Epoch"))
    plt.ylabel("Mean epoch time (seconds, lower is better)")

    # Judul
    if multi_runs:
        plt.suptitle("Multiple run results")
        plt.title(f"GPU: {gpu_name} | Epochs: {num_epochs} ({num_runs} runs) | Data: {dataset_name} | Model: {model_name} | Image size: {image_size} | Batch size: {batch_size}")
    else:
        plt.suptitle("Single run results")
        plt.title(f"GPU: {gpu_name} | Epochs: {num_epochs} | Data: {dataset_name} | Model: {model_name} | Image size: {image_size} | Batch size: {batch_size}")
    plt.legend()

    # Simpan gambar
    if save:
        assert save_path != "", "Please specify a save path to save the model figure to via the save_path parameter."
        plt.savefig(save_path)
        print(f"[INFO] Plot saved to {save_path}")
```

Alurnya: hitung rata-rata, hitung selisih persen (**negatif berarti lebih cepat**), lalu gambar dua pasang batang.

## Buat grafiknya

```python
import os

dir_to_save_figures_in = "pytorch_2_results/figures/"
os.makedirs(dir_to_save_figures_in, exist_ok=True)

save_path_single_run = f"{dir_to_save_figures_in}single_run_{GPU_NAME}_{MODEL_NAME}_{DATASET_NAME}_{IMAGE_SIZE}_train_epoch_time.png"

plot_mean_epoch_times(non_compiled_results=single_run_no_compile_results_df,
                      compiled_results=single_run_compile_results_df,
                      multi_runs=False,
                      save_path=save_path_single_run,
                      save=True)
```

`exist_ok=True` artinya tidak error kalau foldernya sudah ada.

## Kenapa compiled tidak menang?

Pada percobaan dengan A100, rata-rata waktu *training* keduanya **hampir sama**, dan waktu *testing* compiled model justru lebih lama.

Penyebabnya **epoch pertama**. Compiled model sangat lambat di awal, lalu lebih cepat sesudahnya. Dengan hanya 5 epoch, keuntungan belum sempat menutup biaya awal.

Kalau *training*-nya panjang, lain ceritanya. Model computer vision terbaik di torchvision dilatih sampai **600 epoch**. Dengan selisih sekitar 7 detik per epoch:

```text
600 epoch x 7 detik = 4200 detik = 70 menit
```

Makin panjang dan makin berat *training*-nya, makin besar waktu yang dihemat.

## Ringkasan

- Pada single run pendek, biaya epoch pertama menutupi speedup.
- Keuntungan compile membesar pada *training* panjang.
