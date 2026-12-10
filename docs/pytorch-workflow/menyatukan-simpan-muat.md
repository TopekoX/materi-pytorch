# Menyatukan (5): Simpan dan Muat

## Learning objectives

- Menyimpan dan memuat `state_dict` dari model `nn.Linear`.
- Memindahkan model yang dimuat ke device target.
- Memastikan prediksi model yang dimuat sama dengan model asli.

Langkah terakhir adalah menyimpan model terlatih agar hasilnya tidak hilang, lalu memuatnya kembali.

## Simpan

```python
from pathlib import Path

# 1. Buat folder models (aman jika sudah ada)
MODEL_PATH = Path("models")
MODEL_PATH.mkdir(parents=True, exist_ok=True)

# 2. Buat path penyimpanan
MODEL_NAME = "01_pytorch_workflow_model_1.pth"
MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME

# 3. Simpan state_dict model
print(f"Saving model to: {MODEL_SAVE_PATH}")
torch.save(obj=model_1.state_dict(), f=MODEL_SAVE_PATH)
```

```text title="Output"
Saving model to: models/01_pytorch_workflow_model_1.pth
```

`state_dict` yang disimpan berisi parameter hasil training. Sekarang folder `models` berisi dua model tersimpan:
`model_0` dari sub-bab sebelumnya dan `model_1` ini.

Nama file ditulis dengan huruf besar pada `MODEL_PATH`, `MODEL_NAME`, dan `MODEL_SAVE_PATH` karena konstanta dan
hyperparameter sering ditulis demikian. Itu hanya kebiasaan penamaan.

## Muat

Class model sekarang adalah `LinearRegressionModelV2`, yang memakai `nn.Linear` (bukan versi pertama yang
mendefinisikan parameter secara eksplisit). Buat instance baru, lalu muat `state_dict`:

```python
# Instance baru
loaded_model_1 = LinearRegressionModelV2()

# Muat state_dict yang tersimpan
loaded_model_1.load_state_dict(torch.load(f=MODEL_SAVE_PATH))

# Pindahkan ke device target
loaded_model_1.to(device)
```

```text title="Output"
LinearRegressionModelV2(
  (linear_layer): Linear(in_features=1, out_features=1, bias=True)
)
```

Karena semua komputasi memakai kode device agnostic, model yang dimuat juga harus dipindahkan ke `device`. Periksa
`loaded_model_1.state_dict()`: nilainya sama dengan `model_1` yang dilatih tadi.

## Bandingkan prediksi

```python
loaded_model_1.eval()
with torch.inference_mode():
    loaded_model_1_preds = loaded_model_1(X_test)

y_preds == loaded_model_1_preds
```

```text title="Output"
tensor([[True],
        [True],
        [True],
        [True],
        [True],
        [True],
        [True],
        [True],
        [True],
        [True]])
```

Semua `True`: prediksi model yang dimuat sama dengan model yang dilatih (pada device yang sama, misalnya `cuda`).

## Penutup

Selamat, kamu sudah menjalani seluruh alur kerja PyTorch: menyiapkan dan memuat data, membangun model, melatihnya,
membuat prediksi, lalu menyimpan dan memuat model. Langkah training yang kita habiskan waktu untuk memahaminya
akan dipakai di setiap model sepanjang materi ini, dan juga saat kamu membangun model PyTorch sendiri.

Kode training dan testing yang ditulis berulang ini bisa dibungkus menjadi fungsi supaya lebih ringkas. Itu dibahas nanti.

## Ringkasan

- Simpan `state_dict` dengan `torch.save`, muat dengan `load_state_dict(torch.load(...))`.
- Pindahkan model yang dimuat ke `device` target.
- Bandingkan prediksi untuk memastikan model yang dimuat identik dengan aslinya.
- Seluruh alur kerja: data, model, training, prediksi, simpan, dan muat.
