# Statistik EffNetB2

## Learning objectives

- Menghitung jumlah parameter model.
- Mengumpulkan statistik ke dalam dictionary.

## Menghitung parameter

```python
effnetb2_total_params = sum(torch.numel(param) for param in effnetb2.parameters())
effnetb2_total_params
```

```text title="Output"
7705221
```

`torch.numel` menghitung **jumlah elemen** dalam sebuah tensor. Kita menghitungnya untuk setiap tensor parameter, lalu menjumlahkan semuanya.

Mengapa dihitung? Parameter yang banyak membuat file lebih besar, dan umumnya membuat prediksi lebih lama karena lebih banyak perhitungan. Tidak selalu, tetapi ini petunjuk yang berguna.

## Dictionary statistik

```python
effnetb2_stats = {"test_loss": effnetb2_results["test_loss"][-1],
                  "test_acc": effnetb2_results["test_acc"][-1],
                  "number_of_parameters": effnetb2_total_params,
                  "model_size (MB)": pretrained_effnetb2_model_size}
effnetb2_stats
```

`effnetb2_results["test_loss"]` berisi satu nilai per epoch; `[-1]` mengambil nilai **epoch terakhir**.

Karena hanya ada dua eksperimen, dictionary biasa sudah cukup. Kalau eksperimennya banyak, sebaiknya pakai TensorBoard atau layanan seperti Weights & Biases.

## Ringkasan

- Statistik yang dikumpulkan: loss, akurasi, jumlah parameter, dan ukuran model.
- Satu statistik lagi, waktu prediksi, ditambahkan nanti.
