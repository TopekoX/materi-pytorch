# Muat Model

## Learning objectives

- Memuat `state_dict` yang tersimpan ke instance model baru.
- Memakai `torch.load` dan `load_state_dict`.
- Memeriksa bahwa model yang dimuat sama dengan model asli.

Karena yang kita simpan hanya `state_dict`, bukan seluruh model, cara memuatnya adalah:

1. Membuat instance baru dari class model.
2. Memuat `state_dict` yang tersimpan ke instance tersebut.

## `torch.load`

`torch.load` memuat objek yang disimpan dengan `torch.save`. Argumennya `f`, yaitu objek mirip-file, string, atau
path. Itu sebabnya kita membuat objek path (`MODEL_SAVE_PATH`) di sub-bab sebelumnya.

!!! note "Soal device"
    Storage yang mendasari tensor di-deserialize dulu di CPU, lalu dipindahkan ke device tempat ia disimpan. Hal ini
    penting nanti saat memakai GPU.

## Memuat

```python
# Buat instance baru dari class model
loaded_model_0 = LinearRegressionModel()
```

Sebelum memuat apa pun, parameter `loaded_model_0` masih acak, karena baru diinisialisasi. Sekarang muat `state_dict`:

```python
loaded_model_0.load_state_dict(torch.load(f=MODEL_SAVE_PATH))
```

```text title="Output"
<All keys matched successfully>
```

`load_state_dict` tersedia karena `LinearRegressionModel` adalah subclass `nn.Module`. Pesan di atas berarti semua nama
parameter cocok. Periksa nilainya dengan `loaded_model_0.state_dict()`, hasilnya sama dengan `model_0.state_dict()`.

## Uji kesamaan

Cara paling meyakinkan adalah membandingkan prediksi keduanya. Saat membuat prediksi, gunakan mode evaluasi dan
inference mode:

```python
loaded_model_0.eval()
with torch.inference_mode():
    loaded_model_preds = loaded_model_0(X_test)

model_0.eval()
with torch.inference_mode():
    y_preds = model_0(X_test)

y_preds == loaded_model_preds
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

Semua `True`, artinya model yang dimuat memberi prediksi yang sama dengan model asli.

!!! tip "Jika hasilnya `False`"
    Pastikan `y_preds` dibuat dari `model_0` yang sudah dilatih, bukan dari prediksi lama (sebelum training) yang
    masih tersimpan di variabel. Cukup buat ulang `y_preds` dengan `model_0` seperti di atas.

## Sudah cukup untuk sekarang

Dua hal utama sudah dibahas: menyimpan dan memuat `state_dict`. Ada beberapa hal lain di dokumentasi, misalnya
menyimpan seluruh model. Silakan baca tutorialnya sebagai bacaan tambahan.

Dengan ini kita sudah menyelesaikan satu putaran penuh alur kerja PyTorch. Berikutnya, semuanya disatukan kembali
dalam waktu lebih singkat sebagai latihan.

## Kode lengkap

Semua langkah di atas dalam satu sel. Jalankan setelah model disimpan:

```python
# 1. Buat instance baru dari class model
loaded_model_0 = LinearRegressionModel()

# 2. Muat state_dict yang tersimpan
loaded_model_0.load_state_dict(torch.load(f=MODEL_SAVE_PATH))

# 3. Prediksi dengan model yang dimuat
loaded_model_0.eval()
with torch.inference_mode():
    loaded_model_preds = loaded_model_0(X_test)

# 4. Prediksi dengan model asli
model_0.eval()
with torch.inference_mode():
    y_preds = model_0(X_test)

# 5. Bandingkan keduanya
y_preds == loaded_model_preds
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

## Ringkasan

- Memuat `state_dict`: buat instance baru, lalu `load_state_dict(torch.load(f=path))`.
- Model yang dimuat diperiksa dengan membandingkan prediksinya dengan model asli.
- Gunakan `eval()` dan `inference_mode()` saat membuat prediksi.
