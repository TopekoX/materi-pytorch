# Fungsi pred_and_store

## Learning objectives

- Menulis fungsi prediksi yang juga mengukur waktu.
- Memahami mengapa nilai tertentu dipindahkan ke CPU.

## Kode lengkap

```python
import pathlib
import torch
from PIL import Image
from timeit import default_timer as timer
from tqdm.auto import tqdm
from typing import List, Dict

# 1. Fungsi yang mengembalikan daftar dictionary
def pred_and_store(paths: List[pathlib.Path],
                   model: torch.nn.Module,
                   transform: torchvision.transforms,
                   class_names: List[str],
                   device: str = "cuda" if torch.cuda.is_available() else "cpu") -> List[Dict]:

    # 2. Daftar kosong untuk hasil
    pred_list = []

    # 3. Loop semua path
    for path in tqdm(paths):

        # 4. Dictionary untuk satu gambar
        pred_dict = {}

        # 5. Path dan label asli
        pred_dict["image_path"] = path
        class_name = path.parent.stem
        pred_dict["class_name"] = class_name

        # 6. Mulai timer
        start_time = timer()

        # 7. Buka gambar
        img = Image.open(path)

        # 8. Transform, tambah dimensi batch, kirim ke device
        transformed_image = transform(img).unsqueeze(0).to(device)

        # 9. Siapkan model
        model.to(device)
        model.eval()

        # 10. Prediksi
        with torch.inference_mode():
            pred_logit = model(transformed_image)
            pred_prob = torch.softmax(pred_logit, dim=1)
            pred_label = torch.argmax(pred_prob, dim=1)
            pred_class = class_names[pred_label.cpu()]

        # 11. Simpan hasil (dalam bentuk yang berada di CPU)
        pred_dict["pred_prob"] = round(pred_prob.unsqueeze(0).max().cpu().item(), 4)
        pred_dict["pred_class"] = pred_class

        # 12. Hentikan timer
        end_time = timer()
        pred_dict["time_for_pred"] = round(end_time-start_time, 4)

        # 13. Benar atau salah?
        pred_dict["correct"] = class_name == pred_class

        # 14. Masukkan ke daftar
        pred_list.append(pred_dict)

    # 15. Kembalikan daftar
    return pred_list
```

## Penjelasan bagian penting

**Label asli dari path.** Dataset disusun `test/<nama_kelas>/<file>.jpg`, jadi `path.parent.stem` (nama folder induk) adalah labelnya.

**`timer()`** dari modul `timeit` memberi waktu saat ini dalam detik. Selisih dua pemanggilan adalah lamanya proses.

**`unsqueeze(0)`** menambah dimensi batch di depan. Model terbiasa menerima batch, jadi satu gambar pun harus berbentuk `[1, 3, tinggi, lebar]`.

**Dari logit ke nama kelas:**

| Tahap | Fungsi | Hasil |
|---|---|---|
| Logit | `model(...)` | keluaran mentah model |
| Probabilitas | `torch.softmax(..., dim=1)` | angka 0 sampai 1 yang jumlahnya 1 |
| Label | `torch.argmax(..., dim=1)` | indeks probabilitas terbesar |
| Nama kelas | `class_names[...]` | misalnya `"sushi"` |

**Mengapa `.cpu()`?** `class_names` adalah list Python biasa yang hidup di CPU. Tensor yang masih di GPU tidak bisa dipakai sebagai indeksnya dan akan error.
Selain itu, hasil nanti diolah dengan pandas dan matplotlib yang juga bekerja di CPU.

**`.item()`** mengambil angka Python dari tensor berisi satu elemen.

!!! tip "tqdm"
    `tqdm` menampilkan bilah kemajuan sehingga kita tahu loop sedang berjalan sampai mana. `tqdm.auto` otomatis memilih tampilan yang cocok untuk notebook.

## Ringkasan

- Satu dictionary per gambar: path, label asli, probabilitas, prediksi, waktu, dan benar/salah.
- Nilai yang akan dianalisis dipindahkan ke CPU.
