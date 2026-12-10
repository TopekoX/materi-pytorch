# Simpan dan Muat Model

## Learning objectives

- Menyimpan `state_dict` model CNN terbaik ke file.
- Memuat kembali ke instance model baru.
- Memastikan hasil model yang dimuat sama dengan model asli.

Setelah dievaluasi, CNN kita cukup bagus, jadi kita ekspor ke file agar bisa dipakai di tempat lain, lalu kita muat kembali untuk memastikan
penyimpanannya benar. Ini langkah terakhir alur kerja: *save and reload your trained model*. (Bagian ini sudah pernah dibahas di bab PyTorch Workflow.)

## Menyimpan

```python
from pathlib import Path

# Buat direktori model
MODEL_PATH = Path("models")
MODEL_PATH.mkdir(parents=True,
                 exist_ok=True)

# Buat path penyimpanan model
MODEL_NAME = "03_pytorch_computer_vision_model_2.pth"
MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME
MODEL_SAVE_PATH
```

```text title="Output"
PosixPath('models/03_pytorch_computer_vision_model_2.pth')
```

(Pada Windows, tipenya `WindowsPath`.)

- `mkdir(parents=True, exist_ok=True)` membuat direktori beserta induknya, dan tidak error jika sudah ada.
- Menyimpan nama path ke variabel (`MODEL_SAVE_PATH`) membuat kita tidak perlu mengetik ulang path yang rawan salah ketik.
- Ekstensi `.pth` (atau `.pt`) lazim untuk model PyTorch.
- Memecah struktur direktori seperti ini (`data`, `models`, file helper) adalah cara yang baik untuk mengatur proyek.

```python
# Simpan state_dict model
print(f"Saving model to: {MODEL_SAVE_PATH}")
torch.save(obj=model_2.state_dict(),
           f=MODEL_SAVE_PATH)
```

`state_dict` berisi parameter yang dipelajari model (bobot dan bias). Saat `model_2` pertama dibuat, nilainya acak. Setelah dilatih, nilainya
sudah diperbarui sehingga mewakili data latih. Folder `models` kini berisi file model.

## Memuat

Karena yang disimpan hanya `state_dict`, kita harus membuat **instance baru** dari class `FashionMNISTModelV2`. (Jika seluruh model disimpan,
kita bisa langsung memuatnya ke variabel baru. Lihat dokumentasi PyTorch tentang berbagai cara menyimpan model.)

```python
# Instance baru dengan parameter yang sama seperti model yang disimpan
torch.manual_seed(42)
loaded_model_2 = FashionMNISTModelV2(input_shape=1,                    # jumlah kanal warna
                                     hidden_units=10,                  # harus sama dengan model yang disimpan
                                     output_shape=len(class_names))

# Muat state_dict yang tersimpan
loaded_model_2.load_state_dict(torch.load(f=MODEL_SAVE_PATH))

# Kirim ke device target
loaded_model_2 = loaded_model_2.to(device)
```

`input_shape`, `hidden_units`, dan `output_shape` harus **sama** dengan model asli. Jika bentuknya berbeda, akan muncul error bentuk saat memuat
`state_dict`.

## Memastikan hasilnya sama

Mengevaluasi model sama pentingnya dengan melatihnya. Jika model tidak tersimpan dengan benar lalu di-deploy, hasilnya buruk. Karena itu kita evaluasi
model yang dimuat dengan `eval_model` yang sama pada data uji yang sama:

```python
torch.manual_seed(42)

loaded_model_2_results = eval_model(model=loaded_model_2,
                                    data_loader=test_dataloader,
                                    loss_fn=loss_fn,
                                    accuracy_fn=accuracy_fn,
                                    device=device)
loaded_model_2_results
```

Hasilnya harus sangat dekat dengan `model_2_results`: pada percobaan ini loss dan akurasinya sama. Selisih pada desimal kecil mungkin terjadi karena
presisi penyimpanan, tidak masalah selama beberapa angka pertamanya mirip.

Untuk mengeceknya secara terprogram, pakai `torch.isclose`:

```python
torch.isclose(torch.tensor(model_2_results["model_loss"]),
              torch.tensor(loaded_model_2_results["model_loss"]),
              atol=1e-02)
```

```text title="Output"
tensor(True)
```

`atol` adalah toleransi absolut. Jika kamu mengatur `1e-08`, artinya hasil harus sama sampai delapan desimal, yang cukup ketat. Cukup pastikan hasilnya
sama dalam dua atau tiga desimal. Jika selisihnya besar (lebih dari beberapa desimal), periksa kembali apakah penyimpanan model sudah benar dan seed acak diatur.

## Ringkasan

- Simpan `state_dict` dengan `torch.save`, muat dengan `load_state_dict(torch.load(...))` ke instance baru yang parameternya sama.
- Evaluasi model yang dimuat untuk memastikan hasilnya sama dengan model asli.
- `torch.isclose` memeriksa kedekatan hasil dengan toleransi (`atol`).
