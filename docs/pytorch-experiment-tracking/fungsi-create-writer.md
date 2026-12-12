# Fungsi create_writer

## Learning objectives

- Menyimpan tiap eksperimen ke folder log tersendiri.
- Menulis fungsi `create_writer` yang mengembalikan `SummaryWriter`.

Kita baru menyentuh sebagian kecil kemampuan TensorBoard. Fokus bab ini adalah melacak eksperimen secara terprogram, dan kita sudah melihat caranya untuk satu model. Sekarang untuk banyak model.

## Satu eksperimen, satu folder

Secara bawaan `SummaryWriter` menyimpan ke `runs/<tanggal-waktu>_<nama-host>`. Cara yang praktis untuk memisahkan eksperimen: **satu eksperimen = satu folder**, dengan nama yang memuat:

1. **Timestamp** (tahun-bulan-hari, urutan terbalik) agar tahu kapan dijalankan.
2. **Nama eksperimen**.
3. **Nama model**.
4. **Ekstra** (opsional), misalnya jumlah epoch.

Tidak ada aturan baku penamaan folder; ini hanya satu contoh.

## Fungsi create_writer

```python
import os
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

def create_writer(experiment_name: str,
                  model_name: str,
                  extra: str = None) -> SummaryWriter:
    """Membuat instance SummaryWriter yang menyimpan ke direktori log spesifik.

    log_dir berbentuk: runs/TIMESTAMP/experiment_name/model_name/extra
    """
    # Timestamp tanggal saat ini, urutan tahun-bulan-hari
    timestamp = datetime.now().strftime("%Y-%m-%d")

    if extra:
        log_dir = os.path.join("runs", timestamp, experiment_name, model_name, extra)
    else:
        log_dir = os.path.join("runs", timestamp, experiment_name, model_name)

    print(f"[INFO] Created SummaryWriter, saving to: {log_dir}...")
    return SummaryWriter(log_dir=log_dir)
```

- `datetime.now()` memberi waktu sekarang, dan `strftime("%Y-%m-%d")` mengubahnya menjadi teks tahun-bulan-hari.
- `os.path.join(...)` menyusun path dari bagian-bagian di atas.
- Fungsi mengembalikan `SummaryWriter` (bukan hanya string), dengan `log_dir` yang sudah ditentukan.

Contoh pemakaian:

```python
example_writer = create_writer(experiment_name="data_10_percent",
                               model_name="effnetb0",
                               extra="5_epochs")
```

Tanggal pada outputnya bergantung pada hari kamu menjalankannya, bentuknya:

```text title="Output"
[INFO] Created SummaryWriter, saving to: runs/<tanggal>/data_10_percent/effnetb0/5_epochs...
```

Di TensorBoard, kita bisa memfilter berdasarkan bagian nama itu, misalnya semua run dengan 5 epoch atau semua run dengan data 10%. Run ini muncul di daftar setelah di-refresh, tetapi masih kosong
karena belum ada yang ditulis.

**Tantangan:** ubah fungsi `train` agar bisa memakai writer yang dibuat dengan `create_writer`.

## Ringkasan

- Satu eksperimen = satu folder log dengan nama berisi timestamp, nama eksperimen, nama model, dan ekstra.
- `create_writer(...)` mengembalikan `SummaryWriter` yang siap dipakai.
- Nama folder yang rapi memudahkan penyaringan di TensorBoard.
