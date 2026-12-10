# Membuat utils.py

## Learning objectives

- Memahami fungsi file `utils.py` sebagai tempat fungsi utilitas.
- Memindahkan fungsi `save_model` ke skrip.
- Mengingat bahwa semua modul yang dibutuhkan harus diimpor di dalam skrip.

Kita tidak menulis semua kode training ke file sejak awal karena mengimpor fungsi dari file itu satu hal, tetapi berlatih menulis kodenya lebih dulu adalah hal lain. Sekarang kita
sudah cukup berlatih, jadi kita simpan ke file.

## Mengapa `utils.py`

`utils` dalam Python umumnya dipakai untuk berbagai fungsi utilitas. Saat ini kita hanya punya satu: `save_model`. Seiring kode berkembang, fungsinya akan bertambah. Repositori
`torchvision` milik tim PyTorch (`references/classification`) juga memakai pola ini: ada `train.py`, `transforms.py` (jika ada transformasi data yang ingin disimpan), dan `utils.py`
yang berisi fungsi seperti menyimpan bobot model, lengkap dengan docstring serupa gaya kita.

Kita memulai dari notebook karena sifatnya eksploratif: bereksperimen dan memvisualisasikan. Setelah kode berguna, barulah dipindahkan ke skrip.

## Isi skrip

```python
%%writefile going_modular/utils.py
"""
Berisi berbagai fungsi utilitas untuk training dan penyimpanan model PyTorch.
"""
import torch
from pathlib import Path

def save_model(model: torch.nn.Module,
               target_dir: str,
               model_name: str):
    """Menyimpan model PyTorch ke direktori target.

    Args:
      model: Model PyTorch yang akan disimpan.
      target_dir: Direktori tempat menyimpan model.
      model_name: Nama file model. Harus berakhiran ".pth" atau ".pt".

    Example usage:
      save_model(model=model_0,
                 target_dir="models",
                 model_name="05_going_modular_tingvgg_model.pth")
    """
    # Buat direktori target
    target_dir_path = Path(target_dir)
    target_dir_path.mkdir(parents=True, exist_ok=True)

    # Buat path penyimpanan model
    assert model_name.endswith(".pth") or model_name.endswith(".pt"), "model_name harus berakhiran '.pt' atau '.pth'"
    model_save_path = target_dir_path / model_name

    # Simpan state_dict model
    print(f"[INFO] Saving model to: {model_save_path}")
    torch.save(obj=model.state_dict(), f=model_save_path)
```

Awalnya sel ini memberi garis merah (peringatan) karena `torch` belum diimpor. Seperti yang sudah dikatakan, skrip harus mengimpor modul yang dibutuhkan kodenya. Setelah `import torch`
ditambahkan dan sel dijalankan ulang (menimpa `utils.py`), masalahnya hilang.

## Mengedit skrip

Skrip bisa dibuat dengan magic `%%writefile`, atau diedit langsung dengan tangan. Hati-hati: jika kamu menjalankan ulang sel `%%writefile`, file akan ditimpa dan editan manualmu hilang.

Berikutnya, kita sampai ke skrip `train.py`.

## Ringkasan

- `utils.py` menyimpan fungsi utilitas; sekarang baru ada `save_model`.
- Impor modul yang dipakai (`torch`, `Path`) di dalam skrip.
- Alur: eksplorasi di notebook, lalu simpan kode yang berguna sebagai skrip.
