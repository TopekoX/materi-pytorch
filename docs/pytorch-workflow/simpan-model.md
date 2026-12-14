# Simpan Model

## Learning objectives

- Mengenal tiga method utama untuk menyimpan dan memuat model di PyTorch.
- Memahami apa itu `state_dict`.
- Menyimpan `state_dict` model ke file `.pth`.

Model yang sudah dilatih sebaiknya disimpan. Jika notebook Colab terputus, model yang ada di memori ikut hilang dan
semua usaha training sia-sia. Dengan menyimpannya, kamu bisa memakainya lagi di notebook ini, mengirimnya ke
temanmu, atau memakainya seminggu kemudian.

## Tiga method utama

| Method | Fungsi |
| --- | --- |
| `torch.save` | Menyimpan objek PyTorch dalam format *pickle* Python |
| `torch.load` | Memuat objek PyTorch yang sudah disimpan |
| `torch.nn.Module.load_state_dict` | Memuat `state_dict` model yang tersimpan ke model |

Format *pickle* adalah modul Python untuk *serialize* (menyimpan) dan *deserialize* (memuat) objek.

## Apa itu `state_dict`?

`state_dict` adalah dictionary Python biasa yang memetakan setiap layer atau parameter ke tensornya.

```python
model_0.state_dict()
```

Setelah dilatih 200 epoch:

```text title="Output"
OrderedDict([('weights', tensor([0.6990])), ('bias', tensor([0.3093]))])
```

Di model kita hanya ada dua parameter. Pada model dengan jutaan parameter, melihat `state_dict` secara langsung tidak
praktis, tetapi prinsipnya sama: ia menyimpan seluruh parameter hasil training dan keadaannya. Optimizer juga punya
`state_dict`.

Cara yang **direkomendasikan** untuk menyimpan model untuk inference (membuat prediksi) adalah menyimpan
`state_dict`-nya. Ada cara lain, yaitu menyimpan seluruh model. Bacaan tambahan: baca tutorial *Saving and Loading
Models* di dokumentasi PyTorch, dan cari tahu kelebihan dan kekurangan menyimpan seluruh model dibanding hanya `state_dict`.

## Bandingkan sebelum dan sesudah training

Sebelum disimpan, pastikan model yang akan disimpan memang sudah bagus. Pertama, bandingkan `state_dict()` di atas
(`weights` 0.6990, `bias` 0.3093) dengan nilai yang dipakai untuk membuat data:

```python
weight, bias
```

```text title="Output"
(0.7, 0.3)
```

Nilainya sudah sangat dekat. Lalu bandingkan secara visual. `y_preds` adalah prediksi yang dibuat **sebelum**
training, di sub-bab [Inference Mode](inference-mode.md):

```python
plot_predictions(predictions=y_preds);
```

![Prediksi sebelum training, titik merah jauh dari titik hijau](../assets/images/plot-sebelum-training.png)

Sekarang buat prediksi baru dengan model yang sudah dilatih, lalu gambar:

```python
with torch.inference_mode():
    y_preds_new = model_0(X_test)

plot_predictions(predictions=y_preds_new);
```

![Prediksi sesudah 200 epoch, titik merah hampir menimpa titik hijau](../assets/images/plot-sesudah-training.png)

Titik merah yang tadinya jauh di bawah sekarang hampir menimpa titik hijau.

??? example "Kenapa prediksinya harus dibuat ulang?"

    Karena `y_preds_new` menyimpan **hasil hitungan**, bukan rumusnya.

    ```python
    y_preds_new = model_0(X_test)
    ```

    Baris ini artinya "hitung **sekarang** dengan model yang ada, lalu simpan angkanya". Setelah itu angka tersebut tidak
    terhubung lagi dengan model. Contoh kecilnya:

    ```python
    a = 2
    hasil = a * 10   # hasil = 20
    a = 5
    hasil            # tetap 20, bukan 50
    ```

    Supaya `hasil` menjadi 50, baris `hasil = a * 10` harus dijalankan lagi. Begitu juga dengan prediksi model:

    | Urutan | Yang terjadi | Isi `y_preds_new` |
    | --- | --- | --- |
    | 1 | Training 100 epoch | Belum berubah |
    | 2 | `y_preds_new = model_0(X_test)` | Tebakan model **100 epoch** |
    | 3 | Training 200 epoch | **Masih** tebakan 100 epoch |
    | 4 | Buat ulang `y_preds_new` | Tebakan model **200 epoch** |

    Tanpa langkah 4, yang digambar adalah tebakan lama. Jadi, **setelah model dilatih ulang, buat lagi prediksinya
    sebelum menggambar**.

## Menyimpan model

```python
from pathlib import Path

# 1. Buat folder models
MODEL_PATH = Path("models")
MODEL_PATH.mkdir(parents=True, exist_ok=True)

# 2. Buat path penyimpanan
MODEL_NAME = "01_pytorch_workflow_model_0.pth"
MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME
MODEL_SAVE_PATH
```

```text title="Output"
PosixPath('models/01_pytorch_workflow_model_0.pth')
```

Pada Windows, tampilannya `WindowsPath(...)`.

- `pathlib` adalah modul Python untuk mengelola path file. Operator `/` menggabungkan folder dan nama file.
- `mkdir(parents=True, exist_ok=True)` membuat folder tanpa error jika sudah ada.
- Objek PyTorch umumnya berekstensi `.pt` atau `.pth`. Keduanya sama, yang penting jalur simpan dan jalur
  muat konsisten. Nama file diberi awalan `01` agar kelihatan berasal dari bab ini.

Lalu simpan:

```python
# 3. Simpan state_dict model
print(f"Saving model to: {MODEL_SAVE_PATH}")
torch.save(obj=model_0.state_dict(), f=MODEL_SAVE_PATH)
```

```text title="Output"
Saving model to: models/01_pytorch_workflow_model_0.pth
```

Argumen `obj` adalah objek yang disimpan (`state_dict` model terlatih) dan `f` adalah path tujuan.

File tersimpan di panel file Colab. Perhatikan bahwa file di Colab ikut hilang jika instance Colab terputus. Kamu
bisa mengunduhnya ke komputer lokal, atau menyimpannya ke Google Drive. Keduanya punya panduan di dokumentasi Colab.

Kamu juga bisa memeriksanya dengan perintah shell di notebook:

```python
!ls -l models
```

File `01_pytorch_workflow_model_0.pth` akan terdaftar di sana.

## Kode lengkap

Semua langkah di atas dalam satu sel. Jalankan setelah model selesai dilatih:

```python
from pathlib import Path

# 1. Buat folder models
MODEL_PATH = Path("models")
MODEL_PATH.mkdir(parents=True, exist_ok=True)

# 2. Buat path penyimpanan
MODEL_NAME = "01_pytorch_workflow_model_0.pth"
MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME

# 3. Simpan state_dict model
print(f"Saving model to: {MODEL_SAVE_PATH}")
torch.save(obj=model_0.state_dict(), f=MODEL_SAVE_PATH)
```

```text title="Output"
Saving model to: models/01_pytorch_workflow_model_0.pth
```

## Ringkasan

- Simpan model agar hasil training tidak hilang saat notebook terputus.
- Cara yang disarankan: `torch.save(obj=model.state_dict(), f=path)`.
- `state_dict` adalah dictionary parameter model. Ekstensi umumnya `.pth` atau `.pt`.
- Gunakan `pathlib.Path` untuk mengelola path penyimpanan.
